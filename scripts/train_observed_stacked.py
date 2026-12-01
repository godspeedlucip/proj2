"""Train a pure-image residual layer above the immutable MARVEL base."""
from __future__ import annotations
import argparse,copy,fcntl,json,os,random,statistics,time,math
from pathlib import Path
import numpy as np,torch
from rstar_marvel.observed_data import DATA_ROOT,ObservedBank,flip_observed_xy,observed_scan_loss_weights
from rstar_marvel.observed_stacked import STACK_SCHEMA,StackedBaseCache,StackedObservedRefiner
from rstar_marvel.observed_refiner import update_ema
from rstar_marvel.phase_data_v2 import gpu_sample,fixed_target_roi
from scripts.cache_observed_parent import sha,check_provenance
from scripts.train_observed_refiner import save,atomic_json,psnr

@torch.no_grad()
def validate(model,scans,*,target_batch=4):
    model.eval();rows=[];scales=(0.,.25,.5,.75,1.,1.25)
    for bank,cache in scans:
        sse0=ssebase=n=0;errs=[0. for _ in scales]
        for o in bank.fixed:
            s=gpu_sample(bank.resident(o));base=s['parent']+torch.as_tensor(cache.correction(o),device='cuda')
            for j in range(0,len(bank.phases),target_batch):
                ids=list(range(j,min(j+target_batch,len(bank.phases))));roi=torch.stack([fixed_target_roi(s,t) for t in ids]);gt=s['target'][ids]
                if not roi.any():continue
                with torch.autocast('cuda',dtype=torch.float16):pred=model(base,s['parent'],s['sparse'],s['static'],ids,s['coords'])
                b=base[ids];e=(b-gt)[roi];d=(pred-b)[roi];n+=int(roi.sum());sse0+=float((s['parent'][ids]-gt).square()[roi].sum());ssebase+=float(e.square().sum())
                for k,a in enumerate(scales):errs[k]+=float((e+a*d).square().sum())
        if n<=0:raise ValueError('Empty validation ROI')
        rows.append(dict(case=bank.cid,n=n,parent_psnr=psnr(sse0/n),base_psnr=psnr(ssebase/n),psnr_by_scale=[psnr(e/n) for e in errs]))
    gains=[statistics.mean(r['psnr_by_scale'][k]-r['base_psnr'] for r in rows) for k in range(len(scales))];k=max(range(len(scales)),key=lambda i:gains[i]);base=statistics.mean(r['base_psnr'] for r in rows);parent=statistics.mean(r['parent_psnr'] for r in rows)
    return dict(scans=len(rows),all_phases=True,rows=rows,parent_psnr=parent,base_psnr=base,scale=scales[k],gain_over_base=gains[k],delta_psnr=base+gains[k]-parent,raw_delta=base+gains[scales.index(1.)]-parent,scales=list(scales),gain_by_scale=gains)

def train(a):
    torch.set_num_threads(4);torch.manual_seed(a.seed);rng=random.Random(a.seed)
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    p=json.loads(a.provenance.read_text());check_provenance(p);sp=json.loads((DATA_ROOT/'scan_split.json').read_text());selection=json.loads(a.selection.read_text());selection_sha=sha(a.selection)
    if selection['lock']['parent_sha256']!=p['checkpoint_sha256'] or selection['lock']['calibration_sha256']!=p['calibration_sha256']:raise ValueError('Wrong frozen base')
    tr=[c for c in sp['train'] if (a.cache/f'{c}.h5').exists()];va=sp['val']
    if not a.smoke and tr!=sp['train']:raise ValueError('Formal stack requires all44 training scans')
    if not tr or a.bank<1 or a.targets<1 or not 0<=a.ema_decay<1 or not 0<=a.base_jitter<=.2:raise ValueError('Bad stack settings')
    banks={c:ObservedBank(a.banks/f'{c}.h5',p) for c in tr+va};caches={c:StackedBaseCache(a.cache/f'{c}.h5',banks[c],selection_sha) for c in tr+va}
    for c in tr+va:
        if banks[c].split!=('train' if c in tr else 'val') or banks[c].cid!=c:raise ValueError('Wrong bank split')
    opt_model=dict(width=a.width,max_residual=a.max_residual);model=StackedObservedRefiner(**opt_model).cuda();ema=copy.deepcopy(model).eval().requires_grad_(False)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=1e-5);sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda e:max(.02,(1-min(e,a.epochs)/a.epochs)**.9));scaler=torch.cuda.amp.GradScaler()
    protocol=dict(schema=STACK_SCHEMA,input_contract=['base','parent','sparse','static','targets','coords'],base_selection_sha256=selection_sha,base_lock=selection['lock'],parent_sha256=p['checkpoint_sha256'],calibration_sha256=p['calibration_sha256'],train_ids=tr,val_ids=va,smoke=a.smoke,model_options=opt_model,epochs=a.epochs,steps=a.steps,bank=a.bank,targets=a.targets,lr=a.lr,seed=a.seed,ema_decay=a.ema_decay,shared_weight=a.shared_weight,temporal_weight=a.temporal_weight,residual_penalty=a.residual_penalty,base_jitter=a.base_jitter,flip_xy=a.flip_xy)
    start=1;best=-float('inf')
    if a.resume:
        c=torch.load(a.out/'last.pt',map_location='cpu',weights_only=True)
        if c['protocol']!=protocol:raise ValueError('Resume protocol mismatch')
        model.load_state_dict(c['model']);ema.load_state_dict(c['ema_model']);opt.load_state_dict(c['optimizer']);sched.load_state_dict(c['scheduler']);scaler.load_state_dict(c['scaler']);rng.setstate(c['python_rng']);torch.set_rng_state(c['torch_rng']);torch.cuda.set_rng_state(c['cuda_rng']);start=c['epoch']+1;best=c['best']
    elif (a.out/'last.pt').exists():raise FileExistsError('Stack run exists')
    atomic_json(a.out/'protocol.json',protocol);origins={c:banks[c].origins[:a.bank] for c in tr}
    if any(len(o)!=a.bank for o in origins.values()):raise ValueError('Not enough crops')
    for i,c in enumerate(tr+va):
        o=origins[c] if c in tr else banks[c].fixed;banks[c].preload(o);caches[c].preload(o);print('STACK PRELOAD',i+1,len(tr)+len(va),c,len(o),flush=True)
    val=[(banks[c],caches[c]) for c in va];wgt=observed_scan_loss_weights({c:banks[c].baseline_mse for c in tr})
    if start==1:atomic_json(a.out/'initial_validation.json',validate(model,val,target_batch=a.targets))
    for e in range(start,a.epochs+1):
        model.train();st=time.monotonic();losses=[];raw=[];base_mse=[]
        order=[c for _ in range(math.ceil(a.steps/len(tr))) for c in rng.sample(tr,len(tr))][:a.steps]
        for k,c in enumerate(order):
            b=banks[c];o=rng.choice(origins[c]);s=gpu_sample(b.resident(o));cor=torch.as_tensor(caches[c].correction(o),device='cuda')
            if a.flip_xy:
                flips=(rng.random()<.5,rng.random()<.5);s=flip_observed_xy(s,flips);dims=[i-2 for i,v in enumerate(flips) if v]
                if dims:cor=cor.flip(dims)
            base=s['parent']+cor*(1.+rng.uniform(-a.base_jitter,a.base_jitter));ids=sorted(rng.sample(list(range(len(b.phases))),min(a.targets,len(b.phases))));roi=torch.stack([fixed_target_roi(s,t) for t in ids]);gt=s['target'][ids]
            if not roi.any():continue
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):
                pred,shared=model(base,s['parent'],s['sparse'],s['static'],ids,s['coords'],return_shared=True)
                rc=(pred-gt).square()[roi].mean();v=s['valid'].float();shared_gt=((s['target']-base)*v).sum(0)/v.sum(0).clamp_min(1);sr=(shared-shared_gt).square()[roi.any(0)].mean();d=(pred-base[ids]);pen=d.square()[roi].mean();tc=rc*0
                if len(ids)>1:
                    common=roi[1:]&roi[:-1]
                    if common.any():tc=((pred[1:]-pred[:-1])-(gt[1:]-gt[:-1])).square()[common].mean()
                loss=(rc+a.shared_weight*sr+a.temporal_weight*tc+a.residual_penalty*pen)*wgt[c]
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite stack loss')
            scaler.scale(loss).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),1.);scaler.step(opt);scaler.update();update_ema(ema,model,a.ema_decay)
            losses.append(float(loss.detach()));raw.append(float(rc.detach()));base_mse.append(float((base[ids]-gt).square()[roi].mean()))
            if k==0 or (k+1)%20==0:print('STACK STEP',e,k+1,losses[-1],'base',base_mse[-1],flush=True)
            del s,cor,base,pred,shared,loss
        sched.step();v=validate(ema,val,target_batch=a.targets);sel=ema;weights='ema'
        if e%5==0 or a.smoke or e==a.epochs:
            vr=validate(model,val,target_batch=a.targets)
            if vr['gain_over_base']>v['gain_over_base']:v=vr;sel=model;weights='raw'
        info=dict(epoch=e,loss=statistics.mean(losses),recon_mse=statistics.mean(raw),base_mse=statistics.mean(base_mse),validation=v,seconds=time.monotonic()-st,selected_weights=weights);atomic_json(a.out/f'epoch_{e:04d}.json',info)
        isbest=v['gain_over_base']>best
        if isbest:best=v['gain_over_base']
        pay=dict(model=model.state_dict(),ema_model=ema.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),scaler=scaler.state_dict(),epoch=e,best=best,protocol=protocol,python_rng=rng.getstate(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state())
        save(a.out/'last.pt',pay);cand=dict(pay,model=sel.state_dict(),selected_weights=weights,stack_scale=v['scale'])
        if isbest:save(a.out/'best.pt',cand)
        if e%5==0 or e==a.epochs or a.smoke:save(a.out/f'epoch_{e:04d}.pt',cand)
        print('STACK EPOCH',e,'gain over base',v['gain_over_base'],'total delta',v['delta_psnr'],'scale',v['scale'],'best',best,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--provenance',type=Path,required=True);p.add_argument('--selection',type=Path,required=True);p.add_argument('--banks',type=Path,required=True);p.add_argument('--cache',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--epochs',type=int,default=50);p.add_argument('--steps',type=int,default=200);p.add_argument('--bank',type=int,default=24);p.add_argument('--targets',type=int,default=4);p.add_argument('--width',type=int,default=16);p.add_argument('--max-residual',type=float,default=.15);p.add_argument('--lr',type=float,default=1e-4);p.add_argument('--seed',type=int,default=15026);p.add_argument('--ema-decay',type=float,default=.995);p.add_argument('--shared-weight',type=float,default=.3);p.add_argument('--temporal-weight',type=float,default=.15);p.add_argument('--residual-penalty',type=float,default=.2);p.add_argument('--base-jitter',type=float,default=.05);p.add_argument('--flip-xy',action='store_true');p.add_argument('--resume',action='store_true');p.add_argument('--smoke',action='store_true');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/'train.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);(a.out/'train.pid').write_text(str(os.getpid()));train(a)
