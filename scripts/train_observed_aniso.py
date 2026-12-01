"""Train anisotropic full-cross-section image-only MARVEL correction."""
from __future__ import annotations
import argparse,copy,fcntl,json,os,math,random,statistics,time
from pathlib import Path
import torch,numpy as np
from rstar_marvel.observed_data import DATA_ROOT,ObservedBank,observed_scan_loss_weights
from rstar_marvel.observed_aniso import ANISO_FACTOR,ANISO_SCHEMA,AnisoBank,z_regions,predict_aniso_grid,sample_aniso_correction
from rstar_marvel.observed_coarse import COARSE_SCHEMA,CoarseBank,CoarseObservedRefiner,sample_coarse_correction
from rstar_marvel.observed_stacked import StackedBaseCache
from rstar_marvel.observed_encoding import HALF_ENCODING
from rstar_marvel.observed_refiner import update_ema
from rstar_marvel.phase_data_v2 import gpu_sample
from scripts.cache_observed_parent import sha,check_provenance
from scripts.train_observed_refiner import save,atomic_json,psnr


def weighted_mse(e,w):return (e.square()*w).sum()/w.sum().clamp_min(1)

def forward(m,s,ids,**kwargs):return m(s['parent'],s['sparse'],s['static'],ids,s['coords'],**kwargs)

@torch.no_grad()
def validate(model,scans,patches,base_caches,old_model,old_banks,*,target_batch=2,core_z=8,halo_z=4):
    model.eval();old_model.eval();rows=[]
    for bank,d in scans:
        c=bank.meta['case'];q=gpu_sample({k:d[k] for k in ('parent','sparse','static','coords')})
        delta=predict_aniso_grid(model,q,target_batch=target_batch,core_z=core_z,halo_z=halo_z);del q
        old=gpu_sample(old_banks[c]);od=[]
        for j in range(0,len(delta),2):
            ids=list(range(j,min(len(delta),j+2)))
            with torch.autocast('cuda',dtype=torch.float16):pred=forward(old_model,old,ids)
            od.append((pred-old['parent'][ids]).float())
        old_delta=torch.cat(od);del old,od
        p=patches[c];row={k:0. for k in ('a','b','c','d','e','f','base','parent','standalone')};row.update(case=c,n=0)
        for o in p.fixed:
            s=gpu_sample(p.resident(o));cs=s['center'];roi=s['valid'][(slice(None),*cs)].bool();gt=s['target'][(slice(None),*cs)];par=s['parent'][(slice(None),*cs)];base=par+torch.as_tensor(base_caches[c].correction(o)[(slice(None),*cs)],device='cuda')
            old=sample_coarse_correction(old_delta,o,par.shape[-3:]);new=sample_aniso_correction(delta,o,par.shape[-3:]);r=(base-.5*old-gt)[roi];x=old[roi];y=new[roi]
            row['a']+=float(r.square().sum());row['b']+=float((r*x).sum());row['c']+=float(x.square().sum());row['d']+=float((r*y).sum());row['e']+=float(y.square().sum());row['f']+=float((x*y).sum());row['base']+=float((base-gt)[roi].square().sum());row['parent']+=float((par-gt)[roi].square().sum());row['standalone']+=float((par+new-gt)[roi].square().sum());row['n']+=int(roi.sum())
        if not row['n']:raise ValueError('Empty validation ROI')
        rows.append(row);del delta,old_delta
    def score(r,old,new):return psnr((r['a']+2*old*r['b']+old**2*r['c']+2*new*r['d']+new**2*r['e']+2*old*new*r['f'])/r['n'])
    grid=[(a,b) for a in (0.,.25,.5,.75,1.) for b in (0.,.25,.5,.75,1.,1.25)]
    base=statistics.mean(psnr(r['base']/r['n']) for r in rows);parent=statistics.mean(psnr(r['parent']/r['n']) for r in rows)
    points=[(statistics.mean(score(r,a,b) for r in rows),a,b) for a,b in grid];best,old,new=max(points,key=lambda p:(p[0],-abs(p[1]-.5),-p[2]))
    return dict(scans=len(rows),all_phases=True,rows=rows,parent_psnr=parent,base_psnr=base,standalone_delta=statistics.mean(psnr(r['standalone']/r['n']) for r in rows)-parent,old_scale=old,new_scale=new,gain_over_base=best-base,delta_psnr=best-parent)

def main(a):
    torch.set_num_threads(4);torch.manual_seed(a.seed);rng=random.Random(a.seed)
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    p=json.loads(a.provenance.read_text());check_provenance(p);sp=json.loads((DATA_ROOT/'scan_split.json').read_text());selection=json.loads(a.selection.read_text());selection_sha=sha(a.selection);lock=selection['lock']
    tr=[c for c in sp['train'] if (a.banks/f'{c}.h5').exists()];va=sp['val']
    if not a.smoke and tr!=sp['train']:raise ValueError('Formal aniso requires all44')
    if not tr or min(a.targets,a.core_z,a.steps)<1 or a.halo_z<0 or not 0<=a.ema_decay<1:raise ValueError('Bad aniso settings')
    banks={c:AnisoBank(a.banks/f'{c}.h5',p) for c in tr+va}
    for c in tr+va:
        if banks[c].meta['case']!=c or banks[c].meta['split']!=('train' if c in tr else 'val') or banks[c].meta.get('encoding')!=HALF_ENCODING:raise ValueError('Wrong anisotropic split or unchecked half encoding')
    ck=torch.load(a.initialize_from,map_location='cpu',weights_only=True);op=ck['protocol'];options=op['model_options']
    if op['schema']!=COARSE_SCHEMA or op['smoke'] or op['train_ids']!=sp['train'] or op['val_ids']!=va or op['parent_sha256']!=p['checkpoint_sha256'] or op['calibration_sha256']!=p['calibration_sha256'] or sha(a.initialize_from)!=lock['coarse_checkpoint_sha256']:raise ValueError('Only locked pure-image coarse initialization allowed')
    model=CoarseObservedRefiner(**options).cuda();model.load_state_dict(ck['model']);old_model=copy.deepcopy(model).eval().requires_grad_(False);del ck
    aniso_init=None
    if a.initialize_aniso_from:
        ck=torch.load(a.initialize_aniso_from,map_location='cpu',weights_only=True);q=ck['protocol']
        # A diagnostic subset may start from any checkpoint fitted solely on
        # the original training split. Formal training still requires all44.
        allowed_train=set(sp['train']) if a.smoke else set(tr)
        if q.get('schema')!=ANISO_SCHEMA or q['factor']!=list(ANISO_FACTOR) or q['model_options']!=options or q['core_z']!=a.core_z or q['halo_z']!=a.halo_z or q['base_selection_sha256']!=selection_sha or q['base_lock']!=lock or q['parent_sha256']!=p['checkpoint_sha256'] or q['calibration_sha256']!=p['calibration_sha256'] or not set(q['train_ids'])<=allowed_train or q['val_ids']!=va:raise ValueError('Incompatible anisotropic warm start')
        model.load_state_dict(ck['model']);aniso_init=dict(sha256=sha(a.initialize_aniso_from),epoch=ck['epoch'],train_scans=len(q['train_ids']));del ck
    ema=copy.deepcopy(model).eval().requires_grad_(False)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=1e-5);sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda e:max(.02,(1-min(e,a.epochs)/a.epochs)**.9));scaler=torch.cuda.amp.GradScaler()
    protocol=dict(schema=ANISO_SCHEMA,factor=list(ANISO_FACTOR),input_contract=['parent','sparse','static','targets','coords'],parent_sha256=p['checkpoint_sha256'],calibration_sha256=p['calibration_sha256'],base_selection_sha256=selection_sha,base_lock=lock,train_ids=tr,val_ids=va,smoke=a.smoke,model_options=options,initialization=sha(a.initialize_from),core_z=a.core_z,halo_z=a.halo_z,epochs=a.epochs,steps=a.steps,targets=a.targets,lr=a.lr,seed=a.seed,ema_decay=a.ema_decay,shared_weight=a.shared_weight,temporal_weight=a.temporal_weight,flip_xy=a.flip_xy)
    protocol['bank_encoding']=HALF_ENCODING
    if aniso_init:protocol['anisotropic_initialization']=aniso_init
    start=1;best=-float('inf')
    if a.resume:
        c=torch.load(a.out/'last.pt',map_location='cpu',weights_only=True)
        if c['protocol']!=protocol:raise ValueError('Resume protocol mismatch')
        model.load_state_dict(c['model']);ema.load_state_dict(c['ema_model']);opt.load_state_dict(c['optimizer']);sched.load_state_dict(c['scheduler']);scaler.load_state_dict(c['scaler']);rng.setstate(c['python_rng']);torch.set_rng_state(c['torch_rng']);torch.cuda.set_rng_state(c['cuda_rng']);start=c['epoch']+1;best=c['best']
    elif (a.out/'last.pt').exists():raise FileExistsError('Aniso run exists')
    atomic_json(a.out/'protocol.json',protocol);train=[];val=[];patches={};base_caches={};old_banks={}
    for c in tr+va:
        b=banks[c];data=b.load();(train if c in tr else val).append((b,data));print('ANISO PRELOAD',c,b.meta['split'],data['parent'].shape,flush=True)
        if c in va:
            patch=ObservedBank(a.fine_banks/f'{c}.h5',p);patch.preload(patch.fixed);patches[c]=patch;base_caches[c]=StackedBaseCache(a.base_cache/f'{c}.h5',patch,selection_sha);base_caches[c].preload(patch.fixed);old_banks[c]=CoarseBank(a.old_coarse_banks/f'{c}.h5',p).load()
    wgt=observed_scan_loss_weights({c:banks[c].meta['baseline_mse'] for c in tr})
    def val_score(m):return validate(m,val,patches,base_caches,old_model,old_banks,target_batch=a.targets,core_z=a.core_z,halo_z=a.halo_z)
    if start==1:atomic_json(a.out/'initial_validation.json',val_score(model))
    for e in range(start,a.epochs+1):
        st=time.monotonic();model.train();losses=[];bases=[];order=[x for _ in range(math.ceil(a.steps/len(train))) for x in rng.sample(train,len(train))][:a.steps]
        for k,(b,d) in enumerate(order):
            z=d['parent'].shape[1];o=rng.randrange(max(1,z-min(a.core_z,z)+1));reg,center=z_regions(z,o,a.core_z,a.halo_z)
            q=gpu_sample({name:(x[:,reg] if name!='static' else x[reg]) for name,x in d.items()})
            if a.flip_xy:
                dims=[axis for axis in(-2,-1) if rng.random()<.5]
                if dims:q={name:x.flip(dims) for name,x in q.items()}
            ids=sorted(rng.sample(list(range(len(q['parent']))),min(a.targets,len(q['parent']))));w=q['weight'][ids,center];y=q['target'][ids,center];base=q['parent'][ids,center]
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):
                pred,shared,_=forward(model,q,ids,return_components=True);pred=pred[:,center];rc=weighted_mse(pred-y,w);ws=q['weight'][:,center].sum(0);ys=((q['target'][:,center]-q['parent'][:,center])*q['weight'][:,center]).sum(0)/ws.clamp_min(1e-6);sc=weighted_mse(shared[center]-ys,ws);tc=rc*0
                if len(ids)>1:tc=weighted_mse((pred[1:]-pred[:-1])-(y[1:]-y[:-1]),torch.minimum(w[1:],w[:-1]))
                loss=(rc+a.shared_weight*sc+a.temporal_weight*tc)*wgt[b.meta['case']]
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite anisotropic loss')
            scaler.scale(loss).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),1.);scaler.step(opt);scaler.update();update_ema(ema,model,a.ema_decay)
            losses.append(float(loss.detach()));bases.append(float(weighted_mse(base-y,w)))
            if k==0 or (k+1)%20==0:print('ANISO STEP',e,k+1,losses[-1],'base',bases[-1],flush=True)
            del q,pred,shared,loss
        sched.step();v=val_score(ema);chosen=ema;weights='ema'
        if e%5==0 or a.smoke or e==a.epochs:
            r=val_score(model)
            if r['gain_over_base']>v['gain_over_base']:v=r;chosen=model;weights='raw'
        info=dict(epoch=e,loss=statistics.mean(losses),base_mse=statistics.mean(bases),validation=v,selected_weights=weights,seconds=time.monotonic()-st);atomic_json(a.out/f'epoch_{e:04d}.json',info)
        isbest=v['gain_over_base']>best
        if isbest:best=v['gain_over_base']
        pay=dict(model=model.state_dict(),ema_model=ema.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),scaler=scaler.state_dict(),epoch=e,best=best,protocol=protocol,python_rng=rng.getstate(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state());save(a.out/'last.pt',pay);cand=dict(pay,model=chosen.state_dict(),selected_weights=weights,old_scale=v['old_scale'],new_scale=v['new_scale'])
        if isbest:save(a.out/'best.pt',cand)
        if e%5==0 or a.smoke or e==a.epochs:save(a.out/f'epoch_{e:04d}.pt',cand)
        print('ANISO EPOCH',e,'gain over base',v['gain_over_base'],'total',v['delta_psnr'],'standalone',v['standalone_delta'],'old/new',v['old_scale'],v['new_scale'],'best',best,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--provenance',type=Path,required=True);p.add_argument('--selection',type=Path,required=True);p.add_argument('--banks',type=Path,required=True);p.add_argument('--fine-banks',type=Path,required=True);p.add_argument('--base-cache',type=Path,required=True);p.add_argument('--old-coarse-banks',type=Path,required=True);p.add_argument('--initialize-from',type=Path,required=True);p.add_argument('--initialize-aniso-from',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--epochs',type=int,default=45);p.add_argument('--steps',type=int,default=88);p.add_argument('--targets',type=int,default=2);p.add_argument('--core-z',type=int,default=8);p.add_argument('--halo-z',type=int,default=4);p.add_argument('--lr',type=float,default=1e-4);p.add_argument('--ema-decay',type=float,default=.995);p.add_argument('--seed',type=int,default=16026);p.add_argument('--shared-weight',type=float,default=.4);p.add_argument('--temporal-weight',type=float,default=.15);p.add_argument('--flip-xy',action='store_true');p.add_argument('--smoke',action='store_true');p.add_argument('--resume',action='store_true');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/'train.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);(a.out/'train.pid').write_text(str(os.getpid()));main(a)
