"""Wide validation-only common/phase-varying residual calibration diagnostic."""
from pathlib import Path
import argparse,json,math
import numpy as np,torch
from scipy.optimize import minimize
from rstar_marvel.observed_data import DATA_ROOT,SCHEMA,ObservedBank
from rstar_marvel.observed_refiner import ObservedMotionRefiner
from rstar_marvel.observed_inference import ObservedEnsemble
from rstar_marvel.observed_coarse import COARSE_SCHEMA,CoarseBank,CoarseObservedRefiner,sample_coarse_correction
from rstar_marvel.observed_aniso import ANISO_SCHEMA,ANISO_FACTOR,AnisoBank,predict_aniso_grid,sample_aniso_correction
from rstar_marvel.phase_data_v2 import gpu_sample
from scripts.score_observed_coarse_combination import load_checkpoint
from scripts.cache_observed_parent import sha,check_provenance

def gain(rows,w):
    w=np.asarray(w,dtype=np.float64)
    return np.array([10*np.log10(q['a']/max(q['a']+2*w@np.array(q['b'])+w@np.array(q['c'])@w,1e-30)) for q in rows])

def fit(rows,init):
    r=minimize(lambda w:-float(gain(rows,w).mean()),init,method='L-BFGS-B',bounds=[(0.,1.5)]*len(init),options={'ftol':1e-13,'gtol':1e-9,'maxiter':1000})
    if not np.isfinite(r.x).all():raise RuntimeError('Nonfinite calibration')
    return r.x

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
    rows=[]
    for cid in sp['val']:
        bank=ObservedBank(a.banks/f'{cid}.h5',p);d=gpu_sample(CoarseBank(a.coarse_banks/f'{cid}.h5',p).load());parts=[]
        for j in range(0,len(bank.phases),2):
            ids=list(range(j,min(j+2,len(bank.phases))))
            with torch.autocast('cuda',dtype=torch.float16):q=old(d['parent'],d['sparse'],d['static'],ids,d['coords'])
            parts.append((q-d['parent'][ids]).float())
        od=torch.cat(parts);del d,parts;d=AnisoBank(a.aniso_banks/f'{cid}.h5',p).load();ad=predict_aniso_grid(aniso,gpu_sample({k:d[k] for k in ('parent','sparse','static','coords')}),target_batch=ap['targets'],core_z=ap['core_z'],halo_z=ap['halo_z']);del d
        row=dict(case=cid,a=0.,b=[0.]*6,c=[[0.]*6 for _ in range(6)],n=0)
        for o in bank.origins:
            s=gpu_sample(bank.resident(o));cs=s['center'];base=s['parent'][(slice(None),*cs)];gt=s['target'][(slice(None),*cs)];roi=s['valid'][(slice(None),*cs)].bool()
            if not roi.any():continue
            chunks=[]
            for j in range(0,len(bank.phases),a.target_batch):
                ids=list(range(j,min(j+a.target_batch,len(bank.phases))))
                with torch.autocast('cuda',dtype=torch.float16):pred,_=fine(s['parent'],s['sparse'],s['static'],s['spacing'],ids,s['coords'])
                chunks.append((pred[(slice(None),*cs)]-base[ids]).float())
            df=torch.cat(chunks);del chunks
            co=sample_coarse_correction(od,o,base.shape[-3:]);an=sample_aniso_correction(ad,o,base.shape[-3:]);r=(base-gt)[roi].float()*.02;v=[]
            for x in (df,co,an):
                m=x.mean(0,keepdim=True).expand_as(x)
                v.extend((m[roi]*.02,(x-m)[roi]*.02))
            v=torch.stack(v);b=(v@r).double().tolist();c=(v@v.T).double().tolist();row['a']+=float(r.square().sum());row['n']+=len(r)
            for i in range(6):
                row['b'][i]+=b[i]
                for l in range(6):row['c'][i][l]+=c[i][l]
            bank._resident.pop(o,None)
        rows.append(row);print('TEMPORAL SCORE',cid,flush=True)
    init=np.repeat([a.fine_scale,a.coarse_scale,a.aniso_scale],2);w=fit(rows,init);oldgain=gain(rows,init);newgain=gain(rows,w)
    loo=[];looinit=[]
    for i in range(len(rows)):
        ww=fit(rows[:i]+rows[i+1:],init);loo.append(float(gain([rows[i]],ww)[0]));looinit.append(float(oldgain[i]))
    result={'scope':'wide_validation_temporal_diagnostic_only','fine_sha256':[sha(x) for x in a.fine],'coarse_sha256':sha(a.coarse),'aniso_sha256':sha(a.aniso),'scales':w.tolist(),'gain_db':float(newgain.mean()),'incumbent_gain_db':float(oldgain.mean()),'gain_over_incumbent_db':float((newgain-oldgain).mean()),'loo_gain_db':float(np.mean(loo)),'loo_over_incumbent_db':float(np.mean(loo)-np.mean(looinit)),'rows':rows}
    a.out.write_text(json.dumps(result,indent=2));print({k:v for k,v in result.items() if k!='rows'},flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--provenance',type=Path,required=True);p.add_argument('--banks',type=Path,required=True);p.add_argument('--coarse-banks',type=Path,required=True);p.add_argument('--aniso-banks',type=Path,required=True);p.add_argument('--fine',type=Path,nargs='+',required=True);p.add_argument('--fine-weights',type=float,nargs='+',required=True);p.add_argument('--coarse',type=Path,required=True);p.add_argument('--aniso',type=Path,required=True);p.add_argument('--fine-scale',type=float,required=True);p.add_argument('--coarse-scale',type=float,required=True);p.add_argument('--aniso-scale',type=float,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--target-batch',type=int,default=4);run(p.parse_args())
