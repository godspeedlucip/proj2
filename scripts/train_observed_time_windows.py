"""Train only a MARVEL adapter on original mixed contiguous-window PARs."""
from __future__ import annotations
import argparse,copy,fcntl,hashlib,json,math,os,random,statistics,time
from pathlib import Path
import numpy as np
import torch
from rstar_marvel.observed_data import DATA_ROOT,SCHEMA,ObservedBank,FIELDS
from rstar_marvel.observed_time_windows import WINDOW_SCHEMA,EXTRA_WINDOW_SCHEMA,TimeWindowBank,ExtraTimeWindowBank,TimeWindowPARRefiner,initialize_gate_contrast_extension
from rstar_marvel.observed_refiner import ObservedMotionRefiner,update_ema
from rstar_marvel.observed_inference import ObservedEnsemble
from rstar_marvel.phase_data_v2 import CORE,gpu_sample,scan_loss_weights
from scripts.cache_observed_parent import sha
from scripts.train_observed_refiner import psnr,atomic_json,save

INPUT=['parent','sparse','static','base','raw_full','short','full','histograms','counts','views','targets','coords']

def load_base(paths,provenance,split,device='cuda',weights=None):
    models=[];motions=[];records=[]
    for path in paths:
        ck=torch.load(path,map_location='cpu',weights_only=True);q=ck['protocol']
        if q.get('schema')!=SCHEMA or q.get('input_contract')!=['parent','sparse','static','spacing','targets','coords'] or ck.get('stage')!='joint' or q['smoke'] or q['train_ids']!=split['train'] or q['val_ids']!=split['val'] or q['parent_sha256']!=provenance['checkpoint_sha256'] or q['calibration_sha256']!=provenance['calibration_sha256']:raise ValueError('Need fully trained observation-only base, no source-phase PAR')
        m=ObservedMotionRefiner(**q['model_options']).to(device).eval().requires_grad_(False);m.load_state_dict(ck['model']);models.append(m);motions.append(q['motion']);records.append(dict(sha256=sha(path),epoch=ck['epoch'],motion=q['motion']))
    if not models:raise ValueError('Need at least one fine base')
    return ObservedEnsemble(models,motions,weights).eval().requires_grad_(False),records

def base_cache_key(records,weights,target_batch,base_scale,parent_sha256):
    return hashlib.sha256(json.dumps(dict(records=records,weights=weights,target_batch=target_batch,base_scale=base_scale,parent_sha256=parent_sha256,core=list(CORE)),sort_keys=True).encode()).hexdigest()

@torch.no_grad()
def prepare_scan(scan,window,base_model,target_batch,base_scale=1.,base_cache=None):
    rows=[]
    targets=tuple(getattr(window,'targets',range(len(scan.phases))))
    for o in window.origins:
        s=scan.resident(o);cs=s['center'];preds=[];g=None;cached=None;path=None
        if base_cache is not None:
            path=Path(base_cache)/scan.cid/('_'.join(map(str,o))+'__'+'_'.join(map(str,targets))+'.npz');path.parent.mkdir(parents=True,exist_ok=True)
            if path.exists():
                with np.load(path,allow_pickle=False) as f:
                    if set(f)!= {'base','origin','targets'} or tuple(f['origin'])!=tuple(o) or tuple(f['targets'])!=targets or f['base'].shape!=(len(targets),*CORE) or not np.isfinite(f['base']).all():raise ValueError('Invalid frozen base cache')
                    cached=f['base'].astype(np.float32,copy=False)
        if cached is None:
            if base_model is None:cached=np.ascontiguousarray(s['parent'][(list(targets),*cs)],dtype=np.float32)
            else:
                g=gpu_sample(s)
                for j in range(0,len(targets),target_batch):
                    ids=list(targets[j:j+target_batch])
                    with torch.autocast('cuda',dtype=torch.float16):pred,_=base_model(g['parent'],g['sparse'],g['static'],g['spacing'],ids,g['coords'])
                    if base_scale!=1.:pred=g['parent'][ids]+base_scale*(pred-g['parent'][ids])
                    preds.append(pred[(slice(None),*cs)].cpu().numpy().astype(np.float32,copy=False))
                cached=np.concatenate(preds)
            if path is not None:
                tmp=path.with_suffix('.tmp.npz');np.savez(tmp,base=cached,origin=np.asarray(o),targets=np.asarray(targets));tmp.replace(path)
        seq=(slice(None),*cs);v={k:np.ascontiguousarray(s[k][seq] if k!='static' else s[k][cs]) for k in FIELDS};v['coords']=np.ascontiguousarray(s['coords'][seq]);v['base']=v['parent'].copy();v['base'][list(targets)]=cached;v.update(window.read(o));v['views']=window.meta['views'];v['window_targets']=targets;rows.append(v)
        scan._resident.pop(o,None);del g,s
    return rows

def batch(row,ids,flips=(False,False),device='cuda'):
    d={k:torch.as_tensor(row[k],device=device) for k in ('parent','sparse','static','raw_full','coords')}
    for k in ('base','target','valid'):d[k]=torch.as_tensor(row[k][ids],device=device)
    win_ids=[list(row.get('window_targets',range(len(row['parent'])))).index(t) for t in ids]
    for k in ('short','full','histograms','counts'):d[k]=torch.as_tensor(row[k][win_ids],device=device)
    d['views']=row['views'];dims=[i-2 for i,v in enumerate(flips) if v]
    if dims:
        for k in ('parent','sparse','static','raw_full','coords','base','target','valid','short','full'):d[k]=d[k].flip(dims)
    return d

def forward(model,d,ids):
    return model(d['parent'],d['sparse'],d['static'],d['base'],d['raw_full'],d['short'],d['full'],d['histograms'],d['counts'],d['views'],ids,d['coords'])

@torch.no_grad()
def validate(model,scans,targets):
    model.eval();rows=[]
    for scan,patches in scans:
        n=0;s0=s1=s2=b=c=0.
        for row in patches:
            for j in range(0,len(scan.phases),targets):
                ids=list(range(j,min(j+targets,len(scan.phases))));d=batch(row,ids);roi=d['valid'].bool();gt=d['target']
                if not roi.any():continue
                with torch.autocast('cuda',dtype=torch.float16):pred=forward(model,d,ids)
                s0+=float((d['parent'][ids]-gt).square()[roi].sum());s1+=float((d['base']-gt).square()[roi].sum());s2+=float((pred-gt).square()[roi].sum());n+=int(roi.sum())
                e=(d['base']-gt)[roi];z=(pred-d['base'])[roi];b+=float((e*z).sum());c+=float(z.square().sum())
        r=dict(case=scan.cid,voxels=n,parent_psnr=psnr(s0/n),base_psnr=psnr(s1/n),psnr=psnr(s2/n),adapter_moments=dict(a=s1,b=b,c=c,n=n));r['delta_psnr']=r['psnr']-r['parent_psnr'];r['adapter_delta']=r['psnr']-r['base_psnr'];rows.append(r)
    scales=(0.,.25,.5,.75,1.,1.25,1.5,2.);screen=[]
    for scale in scales:
        gain=statistics.mean(psnr((m['a']+2*scale*m['b']+scale*scale*m['c'])/m['n'])-r['parent_psnr'] for r in rows for m in [r['adapter_moments']]);screen.append(dict(scale=scale,delta_psnr=gain))
    best=max(screen,key=lambda q:(q['delta_psnr'],-abs(q['scale']-1)))
    return dict(scans=len(rows),all_phases=True,rows=rows,mean_parent_psnr=statistics.mean(x['parent_psnr'] for x in rows),mean_base_psnr=statistics.mean(x['base_psnr'] for x in rows),mean_psnr=statistics.mean(x['psnr'] for x in rows),delta_psnr=statistics.mean(x['delta_psnr'] for x in rows),adapter_delta=statistics.mean(x['adapter_delta'] for x in rows),scale_screen=screen,recommended_window_scale=best['scale'],calibrated_delta_psnr=best['delta_psnr'])

def main(a):
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    torch.set_num_threads(4);torch.manual_seed(a.seed);rng=random.Random(a.seed)
    p=json.loads(a.provenance.read_text());split=json.loads((DATA_ROOT/'scan_split.json').read_text());tr=[c for c in split['train'] if (a.windows/f'{c}.h5').is_file()];va=split['val']
    if a.smoke_train_limit:
        if not a.smoke or a.smoke_train_limit<1:raise ValueError('Train limit is diagnostic only')
        tr=tr[:a.smoke_train_limit]
    if not a.smoke and tr!=split['train']:raise ValueError('Require complete44 train original window banks')
    if not tr or len(set(a.base_checkpoints))!=len(a.base_checkpoints) or not 0<=a.ema_decay<1 or a.residual_penalty<0:raise ValueError('Invalid training')
    if not 0<=a.base_residual_scale<=2:raise ValueError('Invalid base residual scale')
    if a.base_mode=='parent':
        if a.base_checkpoints or a.base_weights is not None or a.base_cache or a.base_residual_scale!=1.:raise ValueError('Independent parent model cannot take fine base inputs')
        base_model=None;records=[];base_weights='identity_parent'
    else:
        base_model,records=load_base(a.base_checkpoints,p,split,weights=a.base_weights);base_weights='equal' if a.base_weights is None else list(base_model.weights)
    options=dict(width=a.width,window_width=a.window_width,max_residual=a.max_residual)
    if a.architecture!='mixed':options['architecture']=a.architecture
    protocol=dict(schema=WINDOW_SCHEMA,partition='contiguous_acquisition_time_only',input_contract=INPUT,parent_sha256=p['checkpoint_sha256'],calibration_sha256=p['calibration_sha256'],base_checkpoints=records,base_weights=base_weights,base_target_batch=a.base_target_batch,train_ids=tr,val_ids=va,smoke=a.smoke,model_options=options,core=list(CORE),epochs=a.epochs,steps=a.steps,targets=a.targets,seed=a.seed,lr=a.lr,ema_decay=a.ema_decay,flip_xy=a.flip_xy,training='fixed_label_roi_adapter_only')
    if a.base_mode=='parent':protocol['base_mode']='parent'
    if a.base_residual_scale!=1.:protocol['base_residual_scale']=a.base_residual_scale
    base_cache=None
    if a.base_cache:
        key=base_cache_key(records,protocol['base_weights'],a.base_target_batch,a.base_residual_scale,p['checkpoint_sha256']);base_cache=a.base_cache/key
        protocol['base_cache_key']=key
    extra_ids=[c for c in tr if a.extra_windows and (a.extra_windows/f'{c}.h5').is_file()]
    if a.extra_windows:
        if not extra_ids:raise ValueError('No additional original-window train banks')
        protocol['extra_windows']=dict(schema=EXTRA_WINDOW_SCHEMA,train_ids=extra_ids,sha256={c:sha(a.extra_windows/f'{c}.h5') for c in extra_ids})
    if a.residual_penalty:protocol['residual_penalty']=a.residual_penalty
    if a.select_scale:protocol['selection']='fixed_validation_calibrated_window_strength'
    model=TimeWindowPARRefiner(**options).cuda()
    if a.initialize_from:
        ck=torch.load(a.initialize_from,map_location='cpu',weights_only=True);ip=ck['protocol']
        extend=a.architecture=='highres_mix' and ip['model_options']=={**options,'architecture':'highres'}
        if ip.get('schema')!=WINDOW_SCHEMA or ip.get('partition')!='contiguous_acquisition_time_only' or (ip['model_options']!=options and not extend) or ip['base_checkpoints']!=records or ip['base_weights']!=protocol['base_weights'] or ip.get('base_residual_scale',1.)!=a.base_residual_scale or ip['parent_sha256']!=p['checkpoint_sha256'] or ip['calibration_sha256']!=p['calibration_sha256'] or not set(ip['train_ids'])<=set(tr) or ip['val_ids']!=va:raise ValueError('Incompatible original-window warm start')
        if extend:initialize_gate_contrast_extension(model,ck['model'])
        else:model.load_state_dict(ck['model'])
        protocol['initialization']=dict(sha256=sha(a.initialize_from),epoch=ck['epoch'],gate_contrast_extension=extend)
    ema=copy.deepcopy(model).eval().requires_grad_(False);opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=1e-5);sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda e:max(.02,(1-min(e,a.epochs)/a.epochs)**.9));scaler=torch.cuda.amp.GradScaler();best=-float('inf');start=1
    if a.resume:
        ck=torch.load(a.out/'last.pt',map_location='cpu',weights_only=True)
        if ck['protocol']!=protocol:raise ValueError('Resume mismatch')
        model.load_state_dict(ck['model']);ema.load_state_dict(ck['ema_model']);opt.load_state_dict(ck['optimizer']);sched.load_state_dict(ck['scheduler']);scaler.load_state_dict(ck['scaler']);rng.setstate(ck['python_rng']);torch.set_rng_state(ck['torch_rng']);torch.cuda.set_rng_state(ck['cuda_rng']);start=ck['epoch']+1;best=ck['best']
    elif (a.out/'last.pt').exists():raise FileExistsError('Existing run')
    atomic_json(a.out/'protocol.json',protocol);train=[];val=[]
    for name,ids,rows in (('TRAIN',tr,train),('VAL',va,val)):
        for i,cid in enumerate(ids):
            st=time.monotonic();b=ObservedBank(a.banks/f'{cid}.h5',p);w=TimeWindowBank(a.windows/f'{cid}.h5',b,p)
            if b.split!=name.lower() or b.cid!=cid:raise ValueError('Split mismatch')
            patches=prepare_scan(b,w,base_model,a.base_target_batch,a.base_residual_scale,base_cache)
            if name=='TRAIN' and cid in extra_ids:
                extra=ExtraTimeWindowBank(a.extra_windows/f'{cid}.h5',b,p);patches.extend(prepare_scan(b,extra,base_model,a.base_target_batch,a.base_residual_scale,base_cache))
            rows.append((b,patches));print('WINDOW PRELOAD',name,i+1,len(ids),cid,'crops',len(patches),'seconds',round(time.monotonic()-st,1),flush=True)
    del base_model;torch.cuda.empty_cache();weights=scan_loss_weights({b.cid:b.baseline_mse for b,_ in train})
    if start==1:atomic_json(a.out/'initial_validation.json',validate(ema,val,a.targets))
    for e in range(start,a.epochs+1):
        st=time.monotonic();model.train();losses=[];raw=[];before=[];order=[x for _ in range(math.ceil(a.steps/len(train))) for x in rng.sample(train,len(train))][:a.steps]
        for j,(b,patches) in enumerate(order):
            row=rng.choice(patches);available=list(row.get('window_targets',range(len(b.phases))));ids=sorted(rng.sample(available,min(a.targets,len(available))));flips=(rng.random()<.5,rng.random()<.5) if a.flip_xy else (False,False);d=batch(row,ids,flips);roi=d['valid'].bool()
            if not roi.any():continue
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):
                pred=forward(model,d,ids);rc=(pred-d['target']).square()[roi].mean();loss=(rc+a.residual_penalty*(pred-d['base']).square()[roi].mean())*weights[b.cid]
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite window adapter loss')
            scaler.scale(loss).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),1.);scaler.step(opt);scaler.update();update_ema(ema,model,a.ema_decay)
            losses.append(float(loss.detach()));raw.append(float(rc.detach()));before.append(float((d['base']-d['target']).square()[roi].mean()))
            if j==0 or (j+1)%20==0:print('WINDOW STEP',e,j+1,'loss',losses[-1],'base',before[-1],flush=True)
            del d,pred,loss
        sched.step();v=validate(ema,val,a.targets);selected=ema;which='ema'
        key='calibrated_delta_psnr' if a.select_scale else 'delta_psnr'
        if e%5==0 or e==a.epochs or a.smoke:
            w=validate(model,val,a.targets)
            if w[key]>v[key]:v=w;selected=model;which='raw'
        info=dict(epoch=e,train_loss=statistics.mean(losses),train_mse=statistics.mean(raw),base_mse=statistics.mean(before),validation=v,selected_weights=which,seconds=time.monotonic()-st,lr=opt.param_groups[0]['lr']);atomic_json(a.out/f'epoch_{e:04d}.json',info)
        better=v[key]>best
        if better:best=v[key]
        payload=dict(model=model.state_dict(),ema_model=ema.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),scaler=scaler.state_dict(),epoch=e,best=best,protocol=protocol,python_rng=rng.getstate(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state());save(a.out/'last.pt',payload);cand=dict(payload,model=selected.state_dict(),selected_weights=which)
        if better:save(a.out/'best.pt',cand)
        if e%5==0 or e==a.epochs:save(a.out/f'epoch_{e:04d}.pt',cand)
        print('WINDOW EPOCH',e,'val parent delta',v['delta_psnr'],'adapter delta',v['adapter_delta'],'calibrated',v['calibrated_delta_psnr'],'scale',v['recommended_window_scale'],'best',best,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--provenance',type=Path,required=True);p.add_argument('--banks',type=Path,required=True);p.add_argument('--windows',type=Path,required=True);p.add_argument('--extra-windows',type=Path);p.add_argument('--initialize-from',type=Path);p.add_argument('--residual-penalty',type=float,default=0.);p.add_argument('--select-scale',action='store_true');p.add_argument('--base-mode',choices=['ensemble','parent'],default='ensemble');p.add_argument('--base-checkpoints',type=Path,nargs='+',default=[]);p.add_argument('--base-weights',type=float,nargs='+');p.add_argument('--base-residual-scale',type=float,default=1.);p.add_argument('--base-cache',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--width',type=int,default=24);p.add_argument('--window-width',type=int,default=12);p.add_argument('--max-residual',type=float,default=.25);p.add_argument('--architecture',choices=['mixed','highres','highres_mix'],default='mixed');p.add_argument('--epochs',type=int,default=80);p.add_argument('--steps',type=int,default=200);p.add_argument('--targets',type=int,default=2);p.add_argument('--base-target-batch',type=int,default=4);p.add_argument('--lr',type=float,default=2e-4);p.add_argument('--seed',type=int,default=6026);p.add_argument('--ema-decay',type=float,default=.99);p.add_argument('--flip-xy',action='store_true');p.add_argument('--smoke',action='store_true');p.add_argument('--smoke-train-limit',type=int,default=0);p.add_argument('--resume',action='store_true');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/'train.lock').open('a') as f:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);(a.out/'train.pid').write_text(str(os.getpid()));main(a)
