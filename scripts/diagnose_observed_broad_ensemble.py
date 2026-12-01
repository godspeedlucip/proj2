"""Validation-only screening of multiple independently observed residuals."""
from pathlib import Path
import argparse,json,math
import numpy as np,torch
from scipy.optimize import minimize
from rstar_marvel.observed_data import DATA_ROOT,SCHEMA,ObservedBank
from rstar_marvel.observed_refiner import ObservedMotionRefiner
from rstar_marvel.observed_coarse import COARSE_SCHEMA,COARSE_FACTOR,CoarseBank,CoarseObservedRefiner,sample_coarse_correction
from rstar_marvel.observed_aniso import ANISO_SCHEMA,ANISO_FACTOR,AnisoBank,predict_aniso_grid,sample_aniso_correction
from rstar_marvel.phase_data_v2 import gpu_sample
from scripts.score_observed_coarse_combination import load_checkpoint
from scripts.cache_observed_parent import sha,check_provenance
from scripts.diagnose_observed_temporal_fusion import gain

def fit(rows,start,groups,active=None):
    n=len(start);active=set(range(n)) if active is None else set(active)
    # Keep total strength of each resolution group bounded; zero inactive models.
    bounds=[(0.,1.5 if i in active else 0.) for i in range(n)]
    constraints=[]
    for group in groups:
        g=np.array(group,dtype=int)
        constraints.append({'type':'ineq','fun':lambda w,g=g:1.5-float(w[g].sum())})
    x=np.array(start,dtype=np.float64);x[[i for i in range(n) if i not in active]]=0
    result=minimize(lambda w:-float(gain(rows,w).mean()),x,method='SLSQP',bounds=bounds,constraints=constraints,options={'ftol':1e-11,'maxiter':500})
    if not result.success or not np.isfinite(result.x).all():raise RuntimeError(str(result.message))
    return np.maximum(result.x,0)

@torch.no_grad()
def run(a):
    torch.set_num_threads(4);p=json.loads(a.provenance.read_text());check_provenance(p);sp=json.loads((DATA_ROOT/'scan_split.json').read_text())
    models=[];motion=[]
    for path in a.fine:
        m,q=load_checkpoint(path,SCHEMA,p,sp,ObservedMotionRefiner)
        if q['smoke'] or q['train_ids']!=sp['train']:raise ValueError('Non-formal fine')
        models.append(m);motion.append(q['motion'])
    coarse=[]
    for path in a.coarse:
        m,q=load_checkpoint(path,COARSE_SCHEMA,p,sp,CoarseObservedRefiner)
        if q['smoke'] or q['train_ids']!=sp['train'] or q['factor']!=COARSE_FACTOR:raise ValueError('Non-formal coarse')
        coarse.append(m)
    aniso=[];ap=[]
    for path in a.aniso:
        z=torch.load(path,map_location='cpu',weights_only=True);q=z['protocol']
        if q.get('schema')!=ANISO_SCHEMA or q['factor']!=list(ANISO_FACTOR) or q['smoke'] or q['train_ids']!=sp['train'] or q['val_ids']!=sp['val'] or q['parent_sha256']!=p['checkpoint_sha256'] or q['calibration_sha256']!=p['calibration_sha256']:raise ValueError('Non-formal aniso')
        m=CoarseObservedRefiner(**q['model_options']).cuda().eval();m.load_state_dict(z['model']);aniso.append(m);ap.append(q);del z
    paths=[*a.fine,*a.coarse,*a.aniso];k=len(paths);n1=len(models);n2=n1+len(coarse);groups=[list(range(0,n1)),list(range(n1,n2)),list(range(n2,k))]
    if len(a.incumbent)!=k or any(not math.isfinite(x) or x<0 for x in a.incumbent):raise ValueError('Bad incumbent')
    rows=[]
    for cid in sp['val']:
        bank=ObservedBank(a.banks/f'{cid}.h5',p);d=gpu_sample(CoarseBank(a.coarse_banks/f'{cid}.h5',p).load());cd=[]
        for m in coarse:
            parts=[]
            for j in range(0,len(bank.phases),2):
                ids=list(range(j,min(j+2,len(bank.phases))))
                with torch.autocast('cuda',dtype=torch.float16):q=m(d['parent'],d['sparse'],d['static'],ids,d['coords'])
                parts.append((q-d['parent'][ids]).float())
            cd.append(torch.cat(parts))
        del d,parts
        d=AnisoBank(a.aniso_banks/f'{cid}.h5',p).load();d=gpu_sample({x:d[x] for x in ('parent','sparse','static','coords')});ad=[]
        for m,q in zip(aniso,ap):
            ad.append(predict_aniso_grid(m,d,target_batch=q['targets'],core_z=q['core_z'],halo_z=q['halo_z']))
        del d
        row=dict(case=cid,a=0.,b=[0.]*k,c=[[0.]*k for _ in range(k)],n=0)
        for o in bank.origins:
            s=gpu_sample(bank.resident(o));cs=s['center']
            for j in range(0,len(bank.phases),a.target_batch):
                ids=list(range(j,min(j+a.target_batch,len(bank.phases))));seq=(ids,*cs);base=s['parent'][seq];gt=s['target'][seq];roi=s['valid'][seq].bool()
                if not roi.any():continue
                r=(base-gt)[roi].float()*.02;v=[]
                for m,use_motion in zip(models,motion):
                    with torch.autocast('cuda',dtype=torch.float16):q,_=m(s['parent'],s['sparse'],s['static'],s['spacing'],ids,s['coords'],motion=use_motion)
                    v.append((q[(slice(None),*cs)]-base)[roi].float()*.02)
                v.extend(sample_coarse_correction(z[ids],o,base.shape[-3:])[roi]*.02 for z in cd)
                v.extend(sample_aniso_correction(z[ids],o,base.shape[-3:])[roi]*.02 for z in ad)
                v=torch.stack(v);b=(v@r).double().tolist();c=(v@v.T).double().tolist();row['a']+=float(r.square().sum());row['n']+=len(r)
                for i in range(k):
                    row['b'][i]+=b[i]
                    for l in range(k):row['c'][i][l]+=c[i][l]
            bank._resident.pop(o,None)
        rows.append(row);print('BROAD SCORE',cid,flush=True)
        del cd,ad
    init=np.array(a.incumbent);w=fit(rows,init,groups);report={'incumbent':init.tolist(),'incumbent_gain_db':float(gain(rows,init).mean()),'continuous_weights':w.tolist(),'continuous_gain_db':float(gain(rows,w).mean()),'sparse_path':[]}
    # Greedily drop the weakest-by-validation-loss fine component, refitting strengths.
    active=set(np.flatnonzero(w>1e-5));best=w.copy()
    while len(active&set(groups[0]))>=1:
        g=gain(rows,best);report['sparse_path'].append({'weights':best.tolist(),'gain_db':float(g.mean()),'fine_count':len(active&set(groups[0])),'per_scan_gain':g.tolist()})
        if len(active&set(groups[0]))==1:break
        proposals=[]
        for i in active&set(groups[0]):
            v=fit(rows,best,groups,active-{i})
            proposals.append((float(gain(rows,v).mean()),i,v))
        _,drop,best=max(proposals,key=lambda z:z[0]);active.remove(drop)
    loo=[]
    for i in range(len(rows)):
        w=fit(rows[:i]+rows[i+1:],init,groups)
        loo.append(float(gain([rows[i]],w)[0]))
    report['loo_gain_db']=float(np.mean(loo));report['loo_over_incumbent_db']=report['loo_gain_db']-report['incumbent_gain_db']
    result={'scope':'wide_validation_broad_ensemble_diagnostic_only','paths':[str(x) for x in paths],'sha256':[sha(x) for x in paths],'groups':groups,'result':report,'rows':rows}
    a.out.write_text(json.dumps(result,indent=2));print(report,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--provenance',type=Path,required=True);p.add_argument('--banks',type=Path,required=True);p.add_argument('--coarse-banks',type=Path,required=True);p.add_argument('--aniso-banks',type=Path,required=True);p.add_argument('--fine',type=Path,nargs='+',required=True);p.add_argument('--coarse',type=Path,nargs='+',required=True);p.add_argument('--aniso',type=Path,nargs='+',required=True);p.add_argument('--incumbent',type=float,nargs='+',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--target-batch',type=int,default=4);run(p.parse_args())
