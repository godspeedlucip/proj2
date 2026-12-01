"""Fixed-validation covariance of fine, isotropic and anisotropic image residuals."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import torch
from rstar_marvel.observed_data import DATA_ROOT,SCHEMA,ObservedBank
from rstar_marvel.observed_coarse import COARSE_SCHEMA,CoarseBank,CoarseObservedRefiner,sample_coarse_correction
from rstar_marvel.observed_aniso import ANISO_SCHEMA,ANISO_FACTOR,AnisoBank,predict_aniso_grid,sample_aniso_correction
from rstar_marvel.observed_refiner import ObservedMotionRefiner
from rstar_marvel.observed_calibration import choose_joint_candidate_weights
from rstar_marvel.phase_data_v2 import gpu_sample
from scripts.cache_observed_parent import sha,check_provenance
from scripts.score_observed_coarse_combination import load_checkpoint

@torch.no_grad()
def run(a):
    torch.set_num_threads(4);p=json.loads(a.provenance.read_text());check_provenance(p);sp=json.loads((DATA_ROOT/'scan_split.json').read_text())
    if not 1<=len(a.fine)<=4 or bool(a.aniso)!=bool(a.aniso_banks):raise ValueError('Invalid candidate set')
    fine=[];motion=[];protocols=[]
    for path in a.fine:
        m,q=load_checkpoint(path,SCHEMA,p,sp,ObservedMotionRefiner)
        if q['smoke'] or q['train_ids']!=sp['train']:raise ValueError('Full fine training required')
        fine.append(m);motion.append(q['motion']);protocols.append(q)
    old,op=load_checkpoint(a.coarse,COARSE_SCHEMA,p,sp,CoarseObservedRefiner)
    if op['smoke'] or op['train_ids']!=sp['train']:raise ValueError('Full coarse training required')
    aniso=None;ap=None
    if a.aniso:
        saved=torch.load(a.aniso,map_location='cpu',weights_only=True);ap=saved['protocol']
        if ap.get('schema')!=ANISO_SCHEMA or ap['factor']!=list(ANISO_FACTOR) or ap['smoke'] or ap['train_ids']!=sp['train'] or ap['val_ids']!=sp['val'] or ap['parent_sha256']!=p['checkpoint_sha256'] or ap['calibration_sha256']!=p['calibration_sha256']:raise ValueError('Full aniso training required')
        aniso=CoarseObservedRefiner(**ap['model_options']).cuda().eval();aniso.load_state_dict(saved['model']);del saved
    k=len(fine)+1+int(aniso is not None);rows=[]
    for cid in sp['val']:
        bank=ObservedBank(a.banks/f'{cid}.h5',p);cd=CoarseBank(a.coarse_banks/f'{cid}.h5',p);d=gpu_sample(cd.load());parts=[]
        for j in range(0,len(bank.phases),2):
            ids=list(range(j,min(j+2,len(bank.phases))))
            with torch.autocast('cuda',dtype=torch.float16):q=old(d['parent'],d['sparse'],d['static'],ids,d['coords'])
            parts.append((q-d['parent'][ids]).float())
        old_delta=torch.cat(parts);del d,parts
        aniso_delta=None
        if aniso is not None:
            ab=AnisoBank(a.aniso_banks/f'{cid}.h5',p);d=ab.load();q=gpu_sample({n:d[n] for n in ('parent','sparse','static','coords')});aniso_delta=predict_aniso_grid(aniso,q,target_batch=ap['targets'],core_z=ap['core_z'],halo_z=ap['halo_z']);del d,q
        origins=bank.origins if a.all_origins else bank.fixed
        row=dict(case=cid,a=0.,b=[0.]*k,c=[[0.]*k for _ in range(k)],n=0,origins=len(origins))
        for o in origins:
            s=gpu_sample(bank.resident(o));cs=s['center']
            for j in range(0,len(bank.phases),a.target_batch):
                ids=list(range(j,min(j+a.target_batch,len(bank.phases))));seq=(ids,*cs);base=s['parent'][seq];gt=s['target'][seq];roi=s['valid'][seq].bool()
                if not roi.any():continue
                r=(base-gt)[roi].float()*.02;ds=[]
                for model,m in zip(fine,motion):
                    with torch.autocast('cuda',dtype=torch.float16):pred,_=model(s['parent'],s['sparse'],s['static'],s['spacing'],ids,s['coords'],motion=m)
                    ds.append(((pred[(slice(None),*cs)]-base)[roi].float()*.02))
                ds.append(sample_coarse_correction(old_delta[ids],o,base.shape[-3:])[roi].float()*.02)
                if aniso_delta is not None:ds.append(sample_aniso_correction(aniso_delta[ids],o,base.shape[-3:])[roi].float()*.02)
                mat=torch.stack(ds);b=(mat@r).double().tolist();c=(mat@mat.T).double().tolist();row['a']+=float(r.square().sum());row['n']+=len(r)
                for i in range(k):
                    row['b'][i]+=b[i]
                    for l in range(k):row['c'][i][l]+=c[i][l]
            bank._resident.pop(o,None)
        rows.append(row);print('JOINT SCORE',cid,flush=True);del old_delta,aniso_delta
    result=choose_joint_candidate_weights(rows,len(fine),a.incumbent);out=dict(scope='wide_validation_joint_candidate_screen_only' if a.all_origins else 'fixed_validation_joint_candidate_screen_only',fine_sha256=[sha(x) for x in a.fine],coarse_sha256=sha(a.coarse),aniso_sha256=sha(a.aniso) if a.aniso else None,result=result,rows=rows)
    a.out.write_text(json.dumps(out,indent=2));print(result,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--provenance',type=Path,required=True);p.add_argument('--banks',type=Path,required=True);p.add_argument('--coarse-banks',type=Path,required=True);p.add_argument('--fine',type=Path,nargs='+',required=True);p.add_argument('--coarse',type=Path,required=True);p.add_argument('--aniso',type=Path);p.add_argument('--aniso-banks',type=Path);p.add_argument('--incumbent',type=float,nargs='+',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--target-batch',type=int,default=4);p.add_argument('--all-origins',action='store_true');run(p.parse_args())
