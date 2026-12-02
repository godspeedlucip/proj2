"""Validation-only test of observed registration as a complementary residual.

All registration optimization uses observed parent images and geometry-only
support, never target values or the label mask. Labels enter final SSE only.
"""
from pathlib import Path
import argparse,json
import numpy as np,torch
from torch.nn import functional as F
from rstar_marvel.observed_data import DATA_ROOT,SCHEMA,ObservedBank
from rstar_marvel.observed_refiner import ObservedMotionRefiner
from rstar_marvel.observed_inference import ObservedEnsemble
from rstar_marvel.observed_coarse import COARSE_SCHEMA,CoarseBank,CoarseObservedRefiner,sample_coarse_correction
from rstar_marvel.observed_aniso import ANISO_SCHEMA,ANISO_FACTOR,AnisoBank,predict_aniso_grid,sample_aniso_correction
from rstar_marvel.phase_data_v2 import gpu_sample
from scripts.score_observed_coarse_combination import load_checkpoint
from scripts.cache_observed_parent import sha,check_provenance
from scripts.diagnose_observed_broad_ensemble import fit
from scripts.diagnose_observed_temporal_fusion import gain
from scripts.diagnose_observed_alignment_ceiling import oracle_register

def blur(x,k):
    if k==1:return x
    v=x[:,None];r=k//2
    for axis in range(3):
        pad=[0]*6;pad[2*(2-axis):2*(2-axis)+2]=[r,r];ker=[1]*3;ker[axis]=k
        v=F.avg_pool3d(F.pad(v,pad,mode='replicate'),ker,stride=1)
    return v[:,0]

def residuals(parent,ids,spacing,center,kernel,steps,max_mm):
    t=len(parent);k=len(ids);shape=parent.shape[-3:]
    # The registration region is defined by crop geometry, not target support.
    fixed=torch.zeros((k,*shape),device=parent.device,dtype=torch.bool);fixed[(slice(None),*center)]=True
    grid,sup,*_=oracle_register(blur(parent,kernel),ids,spacing,fixed,steps,max_mm)
    with torch.no_grad():
        src=parent[None].expand(k,*parent.shape).reshape(k*t,1,*shape)
        w=F.grid_sample(src,grid,mode='bilinear',padding_mode='border',align_corners=False)[:,0].reshape(k,t,*shape);sup=sup.reshape(k,t,*shape)
        dist=(torch.arange(t,device=parent.device)[None]-torch.as_tensor(ids,device=parent.device)[:,None]).abs().float()
        a=sup.float();b=torch.exp(-dist/1.5)[...,None,None,None]*a
        mean=(w*a).sum(1)/a.sum(1).clamp_min(1);near=(w*b).sum(1)/b.sum(1).clamp_min(1e-6)
        return mean-parent[ids],near-parent[ids]

def run(a):
    torch.set_num_threads(4);p=json.loads(a.provenance.read_text());check_provenance(p);sp=json.loads((DATA_ROOT/'scan_split.json').read_text());mods=[];motion=[]
    for path in a.fine:
        m,q=load_checkpoint(path,SCHEMA,p,sp,ObservedMotionRefiner)
        if q['smoke'] or q['train_ids']!=sp['train']:raise ValueError('Non-formal fine')
        mods.append(m);motion.append(q['motion'])
    fine=ObservedEnsemble(mods,motion,a.fine_weights).eval();old,op=load_checkpoint(a.coarse,COARSE_SCHEMA,p,sp,CoarseObservedRefiner)
    if op['smoke'] or op['train_ids']!=sp['train']:raise ValueError('Non-formal coarse')
    am=[];aps=[]
    for path in a.aniso:
        ck=torch.load(path,map_location='cpu',weights_only=True);q=ck['protocol']
        if q.get('schema')!=ANISO_SCHEMA or q['factor']!=list(ANISO_FACTOR) or q['smoke'] or q['train_ids']!=sp['train'] or q['val_ids']!=sp['val'] or q['parent_sha256']!=p['checkpoint_sha256'] or q['calibration_sha256']!=p['calibration_sha256']:raise ValueError('Non-formal aniso')
        m=CoarseObservedRefiner(**q['model_options']).cuda().eval();m.load_state_dict(ck['model']);am.append(m);aps.append(q);del ck
    if len(am)!=len(a.aniso_weights) or min(a.aniso_weights)<0 or sum(a.aniso_weights)<=0:raise ValueError('Bad aniso weights')
    aw=np.array(a.aniso_weights)/sum(a.aniso_weights);kernels=(1,5,9);names=['fine','coarse','aniso']+[f'k{k}_{name}' for k in kernels for name in ('mean','neighbors')];n=len(names);rows=[]
    for cid in sp['val']:
        bank=ObservedBank(a.banks/f'{cid}.h5',p)
        with torch.no_grad():
            d=gpu_sample(CoarseBank(a.coarse_banks/f'{cid}.h5',p).load());parts=[]
            for j in range(0,len(bank.phases),2):
                ids=list(range(j,min(j+2,len(bank.phases))))
                with torch.autocast('cuda',dtype=torch.float16):q=old(d['parent'],d['sparse'],d['static'],ids,d['coords'])
                parts.append((q-d['parent'][ids]).float())
            od=torch.cat(parts);del d,parts
            d=AnisoBank(a.aniso_banks/f'{cid}.h5',p).load();d=gpu_sample({x:d[x] for x in ('parent','sparse','static','coords')});ad=None
            for m,q,w in zip(am,aps,aw):
                x=predict_aniso_grid(m,d,target_batch=q['targets'],core_z=q['core_z'],halo_z=q['halo_z'])*float(w);ad=x if ad is None else ad+x
            del d
        row=dict(case=cid,a=0.,b=[0.]*n,c=[[0.]*n for _ in range(n)],n=0)
        for o in (bank.origins if a.all_origins else bank.fixed):
            s=gpu_sample(bank.resident(o));cs=s['center'];targets=list(range(len(bank.phases))) if a.all_phases else sorted({0,len(bank.phases)//2,len(bank.phases)-1})
            for j in range(0,len(targets),a.target_batch):
                ids=targets[j:j+a.target_batch];seq=(ids,*cs);p0=s['parent'][seq];gt=s['target'][seq];roi=s['valid'][seq].bool()
                if not roi.any():continue
                with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):q,_=fine(s['parent'],s['sparse'],s['static'],s['spacing'],ids,s['coords'])
                v=[(q[(slice(None),*cs)]-p0)[roi].float()*.02,sample_coarse_correction(od[ids],o,p0.shape[-3:])[roi]*.02,sample_aniso_correction(ad[ids],o,p0.shape[-3:])[roi]*.02]
                for kernel in kernels:
                    corr=residuals(s['parent'],ids,s['spacing'],cs,kernel,a.steps,a.max_mm)
                    v.extend(x[(slice(None),*cs)][roi]*.02 for x in corr)
                r=(p0-gt)[roi].float()*.02;v=torch.stack(v);b=(v@r).double().tolist();c=(v@v.T).double().tolist();row['a']+=float(r.square().sum());row['n']+=len(r)
                for i in range(n):
                    row['b'][i]+=b[i]
                    for l in range(n):row['c'][i][l]+=c[i][l]
            bank._resident.pop(o,None)
        rows.append(row);print('REGISTRATION COMPLEMENT',cid,flush=True)
    init=np.array([a.fine_scale,a.coarse_scale,a.aniso_scale]+[0.]*(n-3));groups=[[0],[1],[2],list(range(3,n))]
    w=fit(rows,init,groups);base=gain(rows,init);loo=[]
    for i in range(len(rows)):
        z=fit(rows[:i]+rows[i+1:],init,groups);loo.append(float(gain([rows[i]],z)[0]))
    result={'scope':'validation_observed_registration_complement_only','wide':a.all_origins,'all_phases':a.all_phases,'names':names,'scales':w.tolist(),'gain_db':float(gain(rows,w).mean()),'incumbent_gain_db':float(base.mean()),'loo_gain_db':float(np.mean(loo)),'loo_over_incumbent_db':float(np.mean(loo)-base.mean()),'rows':rows}
    a.out.write_text(json.dumps(result,indent=2));print({k:v for k,v in result.items() if k!='rows'},flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--provenance',type=Path,required=True);p.add_argument('--banks',type=Path,required=True);p.add_argument('--coarse-banks',type=Path,required=True);p.add_argument('--aniso-banks',type=Path,required=True);p.add_argument('--fine',type=Path,nargs='+',required=True);p.add_argument('--fine-weights',type=float,nargs='+',required=True);p.add_argument('--coarse',type=Path,required=True);p.add_argument('--aniso',type=Path,nargs='+',required=True);p.add_argument('--aniso-weights',type=float,nargs='+',required=True);p.add_argument('--fine-scale',type=float,required=True);p.add_argument('--coarse-scale',type=float,required=True);p.add_argument('--aniso-scale',type=float,required=True);p.add_argument('--steps',type=int,default=35);p.add_argument('--max-mm',type=float,default=4.);p.add_argument('--target-batch',type=int,default=3);p.add_argument('--all-origins',action='store_true');p.add_argument('--all-phases',action='store_true');p.add_argument('--out',type=Path,required=True);run(p.parse_args())
