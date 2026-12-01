"""Train full-field low-frequency MARVEL correction on strict observation banks."""
from __future__ import annotations
import argparse,copy,fcntl,hashlib,json,math,os,random,statistics,time
from pathlib import Path
import torch
from rstar_marvel.observed_data import DATA_ROOT,ObservedBank
from rstar_marvel.observed_coarse import COARSE_SCHEMA,COARSE_FACTOR,CoarseBank,CoarseObservedRefiner,sample_coarse_correction,initialize_dense_coarse
from rstar_marvel.phase_data_v2 import CORE,gpu_sample,scan_loss_weights
from rstar_marvel.observed_refiner import update_ema
from scripts.train_observed_refiner import save,atomic_json,psnr

def forward(m,s,ids,**kw):return m(s['parent'],s['sparse'],s['static'],ids,s['coords'],**kw)

def weighted_mse(r,w):return (r.square()*w).sum()/w.sum().clamp_min(1)

@torch.no_grad()
def validate(model,scans,patches,targets=2):
    model.eval();rows=[]
    for b,data in scans:
        d=gpu_sample(data);patch=patches[b.meta['case']];t=len(d['parent']);n=0;base=sse=coarse0=coarse1=weight=0.
        for j in range(0,t,targets):
            ids=list(range(j,min(j+targets,t)))
            with torch.autocast('cuda',dtype=torch.float16):pr=forward(model,d,ids)
            delta=pr-d['parent'][ids];w=d['weight'][ids];y=d['target'][ids]
            coarse0+=float(((d['parent'][ids]-y).square()*w).sum());coarse1+=float(((pr-y).square()*w).sum());weight+=float(w.sum())
            for o in patch.fixed:
                sample=patch.resident(o);cs=sample['center'];seq=(ids,*cs)
                p=torch.as_tensor(sample['parent'][seq],device='cuda');gt=torch.as_tensor(sample['target'][seq],device='cuda');v=torch.as_tensor(sample['valid'][seq],device='cuda')
                q=sample_coarse_correction(delta,o,p.shape[-3:])
                base+=float((p-gt).square()[v].sum());sse+=float((p+q-gt).square()[v].sum());n+=int(v.sum())
        r=dict(case=b.meta['case'],voxels=n,baseline_psnr=psnr(base/n),psnr=psnr(sse/n),pooled_baseline_psnr=psnr(coarse0/weight),pooled_psnr=psnr(coarse1/weight))
        r['delta_psnr']=r['psnr']-r['baseline_psnr'];rows.append(r)
    return dict(scans=len(rows),all_phases=True,rows=rows,mean_baseline_psnr=statistics.mean(r['baseline_psnr'] for r in rows),mean_psnr=statistics.mean(r['psnr'] for r in rows),delta_psnr=statistics.mean(r['delta_psnr'] for r in rows),pooled_delta_psnr=statistics.mean(r['pooled_psnr']-r['pooled_baseline_psnr'] for r in rows))

def main(a):
    torch.set_num_threads(4);torch.manual_seed(a.seed);rng=random.Random(a.seed)
    if not torch.cuda.is_available():raise RuntimeError('CUDA needed')
    p=json.loads(a.provenance.read_text());sp=json.loads((DATA_ROOT/'scan_split.json').read_text())
    tr=[c for c in sp['train'] if (a.banks/f'{c}.h5').exists()];va=sp['val']
    if not a.smoke and tr!=sp['train']:raise ValueError('Need all44 training banks')
    if not tr or a.targets<1 or not 0<=a.ema_decay<1:raise ValueError('Invalid coarse training')
    trb=[CoarseBank(a.banks/f'{c}.h5',p) for c in tr];vab=[CoarseBank(a.banks/f'{c}.h5',p) for c in va]
    for b,c in zip(trb+vab,tr+va):
        if b.meta['case']!=c or b.meta['split']!=('train' if c in tr else 'val'):raise ValueError('Wrong bank identity')
    options=dict(width=a.width,max_residual=a.max_residual)
    if a.architecture!='mean':options['architecture']=a.architecture
    protocol=dict(schema=COARSE_SCHEMA,factor=COARSE_FACTOR,input_contract=['parent','sparse','static','targets','coords'],parent_sha256=p['checkpoint_sha256'],calibration_sha256=p['calibration_sha256'],train_ids=tr,val_ids=va,smoke=a.smoke,model_options=options,epochs=a.epochs,targets=a.targets,lr=a.lr,seed=a.seed,shared_weight=a.shared_weight,temporal_weight=a.temporal_weight,ema_decay=a.ema_decay,flip_xy=a.flip_xy)
    model=CoarseObservedRefiner(**options).cuda()
    if a.initialize_from:
        initial=torch.load(a.initialize_from,map_location='cpu',weights_only=True);op=initial['protocol']
        extend=a.architecture=='dense_temporal' and op['model_options']=={k:v for k,v in options.items() if k!='architecture'}
        if op.get('schema')!=COARSE_SCHEMA or op['factor']!=COARSE_FACTOR or (op['model_options']!=options and not extend) or op['parent_sha256']!=p['checkpoint_sha256'] or op['calibration_sha256']!=p['calibration_sha256'] or not set(op['train_ids'])<=set(tr) or op['val_ids']!=va:
            raise ValueError('Incompatible observation-only coarse initialization')
        if extend:initialize_dense_coarse(model,initial['model'])
        else:model.load_state_dict(initial['model'])
        protocol['initialization']={'sha256':hashlib.sha256(a.initialize_from.read_bytes()).hexdigest(),'epoch':initial['epoch']}
        if extend:protocol['initialization']['dense_temporal_extension']=True
    ema=copy.deepcopy(model).eval().requires_grad_(False);opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=1e-5)
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda e:max(.02,(1-min(e,a.epochs)/a.epochs)**.9));scaler=torch.cuda.amp.GradScaler()
    start=1;best=-float('inf')
    if a.resume:
        ck=torch.load(a.out/'last.pt',map_location='cpu',weights_only=True)
        if ck['protocol']!=protocol:raise ValueError('Coarse protocol mismatch')
        model.load_state_dict(ck['model']);ema.load_state_dict(ck['ema_model']);opt.load_state_dict(ck['optimizer']);sched.load_state_dict(ck['scheduler']);scaler.load_state_dict(ck['scaler']);rng.setstate(ck['python_rng']);torch.set_rng_state(ck['torch_rng']);torch.cuda.set_rng_state(ck['cuda_rng']);start=ck['epoch']+1;best=ck['best']
    elif (a.out/'last.pt').exists():raise FileExistsError('Coarse run already exists')
    atomic_json(a.out/'protocol.json',protocol)
    train=[];val=[];patches={}
    for b in trb:train.append((b,b.load()));print('COARSE TRAIN',b.meta['case'],flush=True)
    for b in vab:
        val.append((b,b.load()));v=ObservedBank(a.fine_banks/f"{b.meta['case']}.h5",p);v.preload(v.fixed);patches[v.cid]=v;print('COARSE VAL',v.cid,flush=True)
    sw=scan_loss_weights({b.meta['case']:b.meta['baseline_mse'] for b in trb})
    if start==1:atomic_json(a.out/'initial_validation.json',validate(ema,val,patches,a.targets))
    for e in range(start,a.epochs+1):
        st=time.monotonic();model.train();losses=[];raw=[];baseline=[]
        for k,(b,d) in enumerate(rng.sample(train,len(train))):
            s=gpu_sample(d)
            if a.flip_xy:
                dims=[axis for axis in (-2,-1) if rng.random()<.5]
                if dims:s={k:v.flip(dims) for k,v in s.items()}
            ids=sorted(rng.sample(list(range(len(s['parent']))),min(a.targets,len(s['parent']))));w=s['weight'][ids];y=s['target'][ids]
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):
                pred,shared,delta=forward(model,s,ids,return_components=True)
                rc=weighted_mse(pred-y,w);ws=s['weight'].sum(0);ys=((s['target']-s['parent'])*s['weight']).sum(0)/ws.clamp_min(1e-6)
                sc=weighted_mse(shared-ys,ws);tc=pred.sum()*0
                if len(ids)>1:tc=weighted_mse((pred[1:]-pred[:-1])-(y[1:]-y[:-1]),torch.minimum(w[1:],w[:-1]))
                loss=(rc+a.shared_weight*sc+a.temporal_weight*tc)*sw[b.meta['case']]
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite coarse loss')
            scaler.scale(loss).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),1.);scaler.step(opt);scaler.update();update_ema(ema,model,a.ema_decay)
            losses.append(float(loss.detach()));raw.append(float(rc.detach()));baseline.append(float(weighted_mse(s['parent'][ids]-y,w)))
            if k==0 or (k+1)%10==0:print('COARSE STEP',e,k+1,'loss',losses[-1],'base',baseline[-1],flush=True)
            del s,pred,shared,delta,loss
        sched.step();v=validate(ema,val,patches,a.targets);selected=ema;weights='ema'
        if e%5==0 or e==a.epochs:
            rr=validate(model,val,patches,a.targets)
            if rr['delta_psnr']>v['delta_psnr']:v=rr;selected=model;weights='raw'
        info=dict(epoch=e,loss=statistics.mean(losses),recon_mse=statistics.mean(raw),baseline_mse=statistics.mean(baseline),validation=v,selected_weights=weights,seconds=time.monotonic()-st,lr=opt.param_groups[0]['lr']);atomic_json(a.out/f'epoch_{e:04d}.json',info)
        is_best=v['delta_psnr']>best
        if is_best:best=v['delta_psnr']
        pay=dict(model=model.state_dict(),ema_model=ema.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),scaler=scaler.state_dict(),epoch=e,best=best,protocol=protocol,python_rng=rng.getstate(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state())
        save(a.out/'last.pt',pay);cand=dict(pay,model=selected.state_dict(),selected_weights=weights)
        if is_best:save(a.out/'best.pt',cand)
        if e%5==0 or e==a.epochs:save(a.out/f'epoch_{e:04d}.pt',cand)
        print('COARSE EPOCH',e,'val delta',v['delta_psnr'],'pooled delta',v['pooled_delta_psnr'],'best',best,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--provenance',type=Path,required=True);p.add_argument('--banks',type=Path,required=True);p.add_argument('--fine-banks',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--width',type=int,default=16);p.add_argument('--architecture',choices=['mean','dense_temporal'],default='mean');p.add_argument('--max-residual',type=float,default=.3);p.add_argument('--epochs',type=int,default=100);p.add_argument('--targets',type=int,default=2);p.add_argument('--lr',type=float,default=2e-4);p.add_argument('--seed',type=int,default=3026);p.add_argument('--shared-weight',type=float,default=.5);p.add_argument('--temporal-weight',type=float,default=.1);p.add_argument('--ema-decay',type=float,default=.99);p.add_argument('--flip-xy',action='store_true');p.add_argument('--smoke',action='store_true');p.add_argument('--resume',action='store_true');p.add_argument('--initialize-from',type=Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/'train.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);(a.out/'train.pid').write_text(str(os.getpid()));main(a)
