"""Low-capacity train-only ridge correction of remaining image-domain residuals.

This validation diagnostic tests whether a strongly regularized local image
filter can generalize where the nonlinear residual stack overfits. No test
cases, projections, or PAR are accessed.
"""
from pathlib import Path
import argparse,json,statistics,math
import numpy as np,torch
from torch.nn import functional as F
from rstar_marvel.observed_data import DATA_ROOT,ObservedBank,observed_scan_loss_weights
from rstar_marvel.observed_stacked import StackedBaseCache
from rstar_marvel.phase_data_v2 import gpu_sample
from scripts.diagnose_observed_linear import Ridge
from scripts.cache_observed_parent import sha


def blur(x,k):
    v=x.reshape(-1,1,*x.shape[-3:]);r=k//2
    for axis in range(3):
        kernel=[1]*3;pad=[0]*3;kernel[axis]=k;pad[axis]=r
        v=F.avg_pool3d(v,tuple(kernel),stride=1,padding=tuple(pad),count_include_pad=False)
    return v.reshape(x.shape)

def features(s,corr):
    p,f,st=s['parent'].float(),s['sparse'].float(),s['static'].float();base=p+corr;mb,mp,mf=(v.mean(0) for v in (base,p,f));sb,sp,sf=(v.std(0,unbiased=False) for v in (base,p,f));mc=mb-mp;z,y,x=s['coords']
    common=[torch.ones_like(mb),mb,mp,mf,st,mc,mf-mb,st-mb,st-mf,sb,sp,sf,mb.square(),mb.pow(3),z,y,x,z*z,y*y,x*x,mc*mb,(mf-mb)*mb,(st-mb)*mb,mc*sb,(st-mb)*z]
    for k in (3,7,15):
        b,m,g,h=[blur(v,k) for v in (mb,mp,mf,st)];common.extend((mb-b,mp-m,mf-g,st-h,b-m,g-b,h-b,(b-m)*mb))
    bd,pd,fd=base-mb,p-mp,f-mf;cd=corr-mc;t=len(p);rel=torch.linspace(-1,1,t,device=p.device)[:,None,None,None].expand_as(p)
    phase=[bd,pd,fd,cd,fd-bd,rel,rel.square(),bd*mb,pd*mb,fd*mb,cd*mb,bd*z,fd*z,cd*sb,rel*mb,rel*z,rel*mc]
    for k in (3,7,15):
        b,q,g,h=[blur(v,k) for v in (bd,pd,fd,cd)];phase.extend((b,q,g,h,bd-b,pd-q,fd-g,cd-h))
    ix=torch.arange(t,device=p.device);prev=(ix-1).clamp(0,t-1);nxt=(ix+1).clamp(0,t-1)
    for v in (base,p,f,corr):phase.extend((v[prev]-v,v[nxt]-v))
    return base,common,[v-v.mean(0) for v in phase]

def psnr(m):return 10*math.log10(2.5**2/max(m,1e-15))

def run(a):
    torch.set_num_threads(3);rng=np.random.default_rng(17026);p=json.loads(a.provenance.read_text());sp=json.loads((DATA_ROOT/'scan_split.json').read_text());selection=sha(a.selection)
    tr=[ObservedBank(a.banks/f'{c}.h5',p) for c in sp['train']];va=[ObservedBank(a.banks/f'{c}.h5',p) for c in sp['val']];w=observed_scan_loss_weights({b.cid:b.baseline_mse for b in tr});cm=pm=None
    for bank in tr:
        cache=StackedBaseCache(a.cache/f'{bank.cid}.h5',bank,selection)
        if bank.split!='train':raise ValueError('Train only')
        for o in bank.origins[:a.crops]:
            s=gpu_sample(bank.resident(o));corr=torch.as_tensor(cache.correction(o),device='cuda');base,cf,pf=features(s,corr);cs=s['center'];seq=(slice(None),*cs);valid=s['valid'][seq];r=s['target'][seq]-base[seq];count=valid.sum(0);shared=(r*valid).sum(0)/count.clamp_min(1)
            if cm is None:cm=Ridge(len(cf));pm=Ridge(len(pf))
            ci=torch.nonzero(count.flatten()>0).flatten();ci=ci[torch.as_tensor(rng.choice(len(ci),min(a.samples,len(ci)),replace=False),device='cuda')]
            cx=torch.stack([v[cs].flatten()[ci] for v in cf],1).cpu().numpy();cy=shared.flatten()[ci].cpu().numpy();cw=count.flatten()[ci].cpu().numpy()*w[bank.cid]/len(r);cm.add(cx,cy,cw)
            pi=torch.nonzero(valid.flatten()).flatten();pi=pi[torch.as_tensor(rng.choice(len(pi),min(a.samples*len(r),len(pi)),replace=False),device='cuda')]
            px=torch.stack([v[seq].flatten()[pi] for v in pf],1).cpu().numpy();py=(r-shared).flatten()[pi].cpu().numpy();pm.add(px,py,np.full(len(py),w[bank.cid]))
            bank._resident.pop(o,None);cache._resident.pop(o,None);del s,corr,base,cf,pf
        print('RIDGE FIT',bank.cid,flush=True)
    regs=(1e-5,1e-4,1e-3,1e-2,.1);coef=[(cm.fit(x),pm.fit(x)) for x in regs];scales=(0.,.25,.5,.75,1.,1.25);rows=[]
    for bank in va:
        cache=StackedBaseCache(a.cache/f'{bank.cid}.h5',bank,selection);row=dict(case=bank.cid,a=0.,n=0,b=[0.]*len(regs),c=[0.]*len(regs))
        for o in bank.fixed:
            s=gpu_sample(bank.resident(o));corr=torch.as_tensor(cache.correction(o),device='cuda');base,cf,pf=features(s,corr);cs=s['center'];seq=(slice(None),*cs);valid=s['valid'][seq];r=(base[seq]-s['target'][seq])[valid];row['a']+=float(r.square().sum());row['n']+=int(valid.sum());common=torch.stack([v[cs] for v in cf]);phase=torch.stack([v[seq] for v in pf]);del cf,pf
            for i,(cw,pw) in enumerate(coef):
                c=torch.as_tensor(cw,dtype=torch.float32,device='cuda');q=torch.as_tensor(pw,dtype=torch.float32,device='cuda');d=(torch.einsum('i,izyx->zyx',c,common)[None]+torch.einsum('i,itzyx->tzyx',q,phase))[valid];row['b'][i]+=float((r*d).sum());row['c'][i]+=float(d.square().sum())
            bank._resident.pop(o,None);cache._resident.pop(o,None);del s,corr,base,common,phase
        rows.append(row);print('RIDGE VAL',bank.cid,flush=True)
    results=[]
    for i,reg in enumerate(regs):
        for alpha in scales:
            gain=statistics.mean(10*math.log10(x['a']/max(x['a']+2*alpha*x['b'][i]+alpha**2*x['c'][i],1e-20)) for x in rows);results.append(dict(reg=reg,scale=alpha,gain_db=gain))
    best=max(results,key=lambda v:v['gain_db']);result=dict(scope='train_only_ridge_stacked_diagnostic_not_final',train_scans=44,val_scans=6,train_crops=a.crops,base_psnr=statistics.mean(psnr(x['a']/x['n']) for x in rows),best=best,results=results,coefficients=[dict(reg=r,common=c.tolist(),phase=q.tolist()) for r,(c,q) in zip(regs,coef)])
    a.out.write_text(json.dumps(result,indent=2));print('RIDGE BEST',best,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--provenance',type=Path,required=True);p.add_argument('--selection',type=Path,required=True);p.add_argument('--banks',type=Path,required=True);p.add_argument('--cache',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--crops',type=int,default=6);p.add_argument('--samples',type=int,default=2048);run(p.parse_args())
