"""Validation-only screen of reflection-averaged observed fine residuals."""
from pathlib import Path
import argparse,json
import numpy as np,torch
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

@torch.no_grad()
def run(a):
    torch.set_num_threads(4);p=json.loads(a.provenance.read_text());check_provenance(p);sp=json.loads((DATA_ROOT/'scan_split.json').read_text());mods=[];motion=[]
    for path in a.fine:
        m,q=load_checkpoint(path,SCHEMA,p,sp,ObservedMotionRefiner)
        if q['smoke'] or q['train_ids']!=sp['train']:raise ValueError('Non-formal fine model')
        mods.append(m);motion.append(q['motion'])
    fine=ObservedEnsemble(mods,motion,a.fine_weights).eval()
    old,op=load_checkpoint(a.coarse,COARSE_SCHEMA,p,sp,CoarseObservedRefiner)
    if op['smoke'] or op['train_ids']!=sp['train']:raise ValueError('Non-formal coarse model')
    ck=torch.load(a.aniso,map_location='cpu',weights_only=True);ap=ck['protocol']
    if ap.get('schema')!=ANISO_SCHEMA or ap['factor']!=list(ANISO_FACTOR) or ap['smoke'] or ap['train_ids']!=sp['train'] or ap['val_ids']!=sp['val'] or ap['parent_sha256']!=p['checkpoint_sha256'] or ap['calibration_sha256']!=p['calibration_sha256']:raise ValueError('Non-formal anisotropic model')
    aniso=CoarseObservedRefiner(**ap['model_options']).cuda().eval();aniso.load_state_dict(ck['model']);del ck
    flips=((),(-1,),(-2,),(-2,-1));rows=[]
    for cid in sp['val']:
        bank=ObservedBank(a.banks/f'{cid}.h5',p);d=gpu_sample(CoarseBank(a.coarse_banks/f'{cid}.h5',p).load());parts=[]
        for j in range(0,len(bank.phases),2):
            ids=list(range(j,min(j+2,len(bank.phases))))
            with torch.autocast('cuda',dtype=torch.float16):q=old(d['parent'],d['sparse'],d['static'],ids,d['coords'])
            parts.append((q-d['parent'][ids]).float())
        od=torch.cat(parts);del d,parts;d=AnisoBank(a.aniso_banks/f'{cid}.h5',p).load();ad=predict_aniso_grid(aniso,gpu_sample({k:d[k] for k in ('parent','sparse','static','coords')}),target_batch=ap['targets'],core_z=ap['core_z'],halo_z=ap['halo_z']);del d
        row=dict(case=cid,a=0.,b=[0.]*6,c=[[0.]*6 for _ in range(6)],n=0)
        for o in (bank.origins if a.all_origins else bank.fixed):
            s=gpu_sample(bank.resident(o));cs=s['center']
            for j in range(0,len(bank.phases),a.target_batch):
                ids=list(range(j,min(j+a.target_batch,len(bank.phases))));seq=(ids,*cs);base=s['parent'][seq];gt=s['target'][seq];roi=s['valid'][seq].bool()
                if not roi.any():continue
                r=(base-gt)[roi].float()*.02;v=[]
                for dims in flips:
                    f=(lambda x:x.flip(dims)) if dims else (lambda x:x)
                    with torch.autocast('cuda',dtype=torch.float16):q,_=fine(f(s['parent']),f(s['sparse']),f(s['static']),s['spacing'],ids,f(s['coords']))
                    v.append((f(q)[(slice(None),*cs)]-base)[roi].float()*.02)
                v.extend((sample_coarse_correction(od[ids],o,base.shape[-3:])[roi]*.02,sample_aniso_correction(ad[ids],o,base.shape[-3:])[roi]*.02))
                v=torch.stack(v);b=(v@r).double().tolist();c=(v@v.T).double().tolist();row['a']+=float(r.square().sum());row['n']+=len(r)
                for i in range(6):
                    row['b'][i]+=b[i]
                    for l in range(6):row['c'][i][l]+=c[i][l]
            bank._resident.pop(o,None)
        rows.append(row);print('REFLECTION SCORE',cid,flush=True)
    init=np.array([a.fine_scale,0,0,0,a.coarse_scale,a.aniso_scale]);groups=[list(range(4)),[4],[5]]
    w=fit(rows,init,groups);base=gain(rows,init)
    uniform=np.array([a.fine_scale/4]*4+[a.coarse_scale,a.aniso_scale]);loo=[]
    for i in range(len(rows)):
        t=fit(rows[:i]+rows[i+1:],init,groups);loo.append(float(gain([rows[i]],t)[0]))
    result={'scope':'validation_reflection_diagnostic_only','wide':a.all_origins,'fine_sha256':[sha(x) for x in a.fine],'coarse_sha256':sha(a.coarse),'aniso_sha256':sha(a.aniso),'scales':w.tolist(),'gain_db':float(gain(rows,w).mean()),'incumbent_gain_db':float(base.mean()),'uniform_gain_db':float(gain(rows,uniform).mean()),'loo_gain_db':float(np.mean(loo)),'loo_over_incumbent_db':float(np.mean(loo)-base.mean()),'rows':rows}
    a.out.write_text(json.dumps(result,indent=2));print({k:v for k,v in result.items() if k!='rows'},flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--provenance',type=Path,required=True);p.add_argument('--banks',type=Path,required=True);p.add_argument('--coarse-banks',type=Path,required=True);p.add_argument('--aniso-banks',type=Path,required=True);p.add_argument('--fine',type=Path,nargs='+',required=True);p.add_argument('--fine-weights',type=float,nargs='+',required=True);p.add_argument('--coarse',type=Path,required=True);p.add_argument('--aniso',type=Path,required=True);p.add_argument('--fine-scale',type=float,required=True);p.add_argument('--coarse-scale',type=float,required=True);p.add_argument('--aniso-scale',type=float,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--target-batch',type=int,default=11);p.add_argument('--all-origins',action='store_true');run(p.parse_args())
