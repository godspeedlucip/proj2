"""Fixed-ROI image-only context ensemble diagnostic, never test selection."""
import argparse,itertools,json,statistics,math,time
from pathlib import Path
import numpy as np,torch
from rstar_marvel.observed_data import DATA_ROOT,PARENT_ONLY_ROOT,ObservedScan,SCHEMA
from rstar_marvel.observed_refiner import ObservedMotionRefiner
from rstar_marvel.observed_inference import ObservedEnsemble
from rstar_marvel.phase_data_v2 import CORE,HALO,gpu_sample
from scripts.cache_observed_parent import _check_existing,sha

def psnr(sse,n):return 10*math.log10(2.5**2/max(sse/n,1e-15))

@torch.no_grad()
def predict(m,s,batch):
    g=gpu_sample(s);cs=s['center'];out=[];t=len(g['parent'])
    for j in range(0,t,batch):
        ids=list(range(j,min(j+batch,t)))
        with torch.autocast('cuda',dtype=torch.float16):q,_=m(g['parent'],g['sparse'],g['static'],g['spacing'],ids,g['coords'])
        out.append(q[(slice(None),*cs)].cpu().numpy())
    return np.concatenate(out)

def run(a):
    torch.set_num_threads(4);p=json.loads(a.provenance.read_text());sp=json.loads((DATA_ROOT/'scan_split.json').read_text());models=[];motion=[]
    for path in a.checkpoints:
        ck=torch.load(path,map_location='cpu',weights_only=True);q=ck['protocol']
        if q['schema']!=SCHEMA or q['smoke'] or q['train_ids']!=sp['train'] or q['val_ids']!=sp['val'] or q['parent_sha256']!=p['checkpoint_sha256'] or q['calibration_sha256']!=p['calibration_sha256']:raise ValueError('Wrong pure image candidate')
        m=ObservedMotionRefiner(**q['model_options']).cuda().eval();m.load_state_dict(ck['model']);models.append(m);motion.append(q['motion'])
    model=ObservedEnsemble(models,motion,a.weights).eval();rows=[];st=time.monotonic()
    axes=[np.maximum(.1,np.sin(np.pi*(np.arange(n)+.5)/n)) for n in CORE];taper=(axes[0][:,None,None]*axes[1][None,:,None]*axes[2][None,None,:]).astype(np.float32)
    for cid in sp['val']:
        _check_existing(PARENT_ONLY_ROOT,cid,'val',p);scan=ObservedScan(cid,'val',PARENT_ONLY_ROOT);errs=np.zeros(4,np.float64);nvox=0
        for origin in scan.fixed:
            s=scan.read(origin);cs=s['center'];seq=(slice(None),*cs);base=s['parent'][seq];gt=s['target'][seq];roi=s['valid'][seq];initial=predict(model,s,a.target_batch)
            d0=initial-base;acc=d0.copy();den=np.ones(CORE,np.float32);wacc=d0*taper;wden=taper.copy()
            shifts=set(tuple(max(0,min(n-c,o+h)) for o,n,c,h in zip(origin,scan.shape,CORE,z)) for z in itertools.product(*[(-c//2,c//2) for c in CORE]));shifts.discard(tuple(origin))
            for o in shifts:
                q=scan.read(o);delta=predict(model,q,a.target_batch)-q['parent'][(slice(None),*q['center'])]
                lo=tuple(max(x,y) for x,y in zip(origin,o));hi=tuple(min(x+c,y+c) for x,y,c in zip(origin,o,CORE))
                if any(x>=y for x,y in zip(lo,hi)):continue
                src=tuple(slice(x-z,y-z) for x,y,z in zip(lo,hi,o));dst=tuple(slice(x-z,y-z) for x,y,z in zip(lo,hi,origin));v=delta[(slice(None),*src)]
                acc[(slice(None),*dst)]+=v;den[dst]+=1;wacc[(slice(None),*dst)]+=v*taper[src];wden[dst]+=taper[src]
            preds=(base,initial,base+acc/den,base+wacc/wden)
            for i,v in enumerate(preds):errs[i]+=np.square((v-gt)[roi]).sum(dtype=np.float64)
            nvox+=int(roi.sum())
        vals=[psnr(x,nvox) for x in errs];r=dict(case=cid,baseline=vals[0],single=vals[1],uniform=vals[2],tapered=vals[3],single_gain=vals[1]-vals[0],uniform_gain=vals[2]-vals[0],tapered_gain=vals[3]-vals[0],seconds=time.monotonic()-st);rows.append(r);print('CONTEXT',r,flush=True)
    result=dict(scope='fixed_validation_context_diagnostic_image_only',schema=SCHEMA,checkpoint_sha256=[sha(x) for x in a.checkpoints],weights=list(model.weights),rows=rows,mean={k:statistics.mean(r[k] for r in rows) for k in ('single_gain','uniform_gain','tapered_gain')});a.out.write_text(json.dumps(result,indent=2));print(result['mean'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--provenance',type=Path,required=True);p.add_argument('--checkpoints',type=Path,nargs='+',required=True);p.add_argument('--weights',type=float,nargs='+',required=True);p.add_argument('--target-batch',type=int,default=4);p.add_argument('--out',type=Path,required=True);run(p.parse_args())
