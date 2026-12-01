"""Train-only linear multiscale residual probe, fixed validation only, no PAR.

This is a diagnostic of the remaining observable residual signal; not a test
candidate or substitute for the MARVEL model.
"""
from pathlib import Path
import argparse,json,statistics,math
import numpy as np
from scipy.ndimage import gaussian_filter
from rstar_marvel.observed_data import DATA_ROOT,ObservedBank,SCHEMA
from rstar_marvel.phase_data_v2 import scan_loss_weights

def blur(a,sigma):
    return gaussian_filter(a,(0,sigma,sigma,sigma) if a.ndim==4 else sigma,mode='nearest')
def features(s):
    p=s['parent'];f=s['sparse'];st=s['static'];mp=p.mean(0);mf=f.mean(0);sd=p.std(0);sf=f.std(0)
    z,y,x=s['coords']
    common=[np.ones_like(mp),mp,mf,st,mp**2,mp**3,mf-mp,st-mp,st-mf,sd,sf,z,y,x,z*z,y*y,x*x]
    common.extend([z*(st-mp),z*(mf-mp),mp*(st-mp),mp*(mf-mp),sd*mp,sf*mp])
    for sigma in (1.,2.,4.):
        bp,bf,bs=[blur(a,sigma) for a in (mp,mf,st)]
        common.extend((mp-bp,mf-bf,st-bs,bf-bp,bs-bp))
    for a in (mp,mf,st):
        gs=np.gradient(a);mag=np.sqrt(sum(g*g for g in gs)+1e-10)
        common.append(mag)
    pd=p-mp;fd=f-mf
    t=len(p);rel=np.broadcast_to(np.linspace(-1,1,t,dtype=np.float32)[:,None,None,None],p.shape)
    phase=[pd,fd,rel,pd*mp,fd*mp,pd*z,fd*z,rel*mp,rel*z]
    for sigma in (1.,2.,4.):
        bp,bf=blur(pd,sigma),blur(fd,sigma);phase.extend((bp,bf,pd-bp,fd-bf))
    prev=np.maximum(np.arange(t)-1,0);nxt=np.minimum(np.arange(t)+1,t-1)
    phase.extend((p[prev]-p,p[nxt]-p,f[prev]-f,f[nxt]-f))
    phase=[a-a.mean(0) for a in phase]
    return common,phase

class Ridge:
    def __init__(self,n):self.g=np.zeros((n,n),np.float64);self.r=np.zeros(n,np.float64);self.weight=0.
    def add(self,x,y,w):
        x=x.astype(np.float64);y=y.astype(np.float64);w=np.asarray(w,np.float64)
        self.g+=x.T@(x*w[:,None]);self.r+=x.T@(y*w);self.weight+=w.sum()
    def fit(self,l2):
        scale=np.sqrt(np.maximum(np.diag(self.g)/max(self.weight,1e-12),1e-10))
        g=self.g/scale[:,None]/scale[None,:];r=self.r/scale
        coef=np.linalg.solve(g+np.eye(len(scale))*self.weight*l2,r)
        return coef/scale

def psnr(mse):return 10*math.log10(2.5**2/max(mse,1e-15))
def fit(a):
    prov=json.loads(a.provenance.read_text())
    split=json.loads((DATA_ROOT/'scan_split.json').read_text())
    scans=[ObservedBank(a.banks/f'{c}.h5',prov) for c in split['train']]
    vs=[ObservedBank(a.banks/f'{c}.h5',prov) for c in split['val']]
    weights=scan_loss_weights({s.cid:s.baseline_mse for s in scans});rng=np.random.default_rng(2026)
    common_model=phase_model=None
    for s in scans:
        for origin in s.origins[:a.crops]:
            x=s.resident(origin);cs=x['center'];seq=(slice(None),*cs)
            valid=x['valid'][seq];error=x['target'][seq]-x['parent'][seq]
            count=valid.sum(0);shared=(error*valid).sum(0)/np.maximum(count,1)
            common,phase=features(x)
            if common_model is None:common_model=Ridge(len(common));phase_model=Ridge(len(phase))
            ci=np.flatnonzero(count.ravel()>0)
            ci=rng.choice(ci,min(len(ci),a.samples),replace=False)
            cx=np.stack([f[cs].ravel()[ci] for f in common],1)
            common_model.add(cx,shared.ravel()[ci],np.ones(len(ci))*weights[s.cid]*count.ravel()[ci]/len(error))
            pi=np.flatnonzero(valid.ravel())
            pi=rng.choice(pi,min(len(pi),a.samples*len(error)),replace=False)
            px=np.stack([f[seq].ravel()[pi] for f in phase],1)
            phase_model.add(px,(error-shared).ravel()[pi],np.full(len(pi),weights[s.cid]))
            s._resident.pop(origin,None)
        print('FIT',s.cid,flush=True)
    regs=(1e-5,1e-4,1e-3,1e-2)
    coeff=[(common_model.fit(r),phase_model.fit(r)) for r in regs]
    rows=[]
    for s in vs:
        n=0;base=0.;sse=[0.]*len(regs);common_sse=[0.]*len(regs);phase_sse=[0.]*len(regs)
        for origin in s.fixed:
            x=s.resident(origin);cs=x['center'];seq=(slice(None),*cs)
            valid=x['valid'][seq];error=x['parent'][seq]-x['target'][seq]
            common,phase=features(x)
            n+=int(valid.sum());base+=float(np.square(error[valid]).sum())
            for i,(cw,pw) in enumerate(coeff):
                c=sum(v*f[cs] for v,f in zip(cw,common))
                p=sum(v*f[seq] for v,f in zip(pw,phase))
                sse[i]+=float(np.square((error+c+p)[valid]).sum())
                common_sse[i]+=float(np.square((error+c)[valid]).sum())
                phase_sse[i]+=float(np.square((error+p)[valid]).sum())
            s._resident.pop(origin,None)
        row=dict(case=s.cid,base=psnr(base/n),scores=[dict(reg=r,psnr=psnr(q/n),common_only=psnr(c/n),phase_only=psnr(p/n)) for r,q,c,p in zip(regs,sse,common_sse,phase_sse)])
        print('VAL',row,flush=True);rows.append(row)
    base=statistics.mean(r['base'] for r in rows)
    scores=[dict(reg=r,delta=statistics.mean(x['scores'][i]['psnr'] for x in rows)-base,
                 common_delta=statistics.mean(x['scores'][i]['common_only'] for x in rows)-base,
                 phase_delta=statistics.mean(x['scores'][i]['phase_only'] for x in rows)-base) for i,r in enumerate(regs)]
    result=dict(scope='train_only_linear_signal_diagnostic_not_final',schema=SCHEMA,train_scans=len(scans),val_scans=len(vs),
                train_crops=a.crops,base=base,scores=scores,rows=rows)
    a.out.write_text(json.dumps(result,indent=2));print(scores,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--provenance',type=Path,required=True);p.add_argument('--banks',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--crops',type=int,default=4);p.add_argument('--samples',type=int,default=2048);a=p.parse_args();fit(a)
