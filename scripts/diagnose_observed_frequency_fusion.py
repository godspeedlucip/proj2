"""Validation-only frequency separation of the fine image residual.

A bounded low/high residual strength search tests whether the fine and full
field corrections overlap mainly at low spatial frequencies. No test data or
projection-domain quantities are accessed.
"""
from pathlib import Path
import argparse,json,itertools,statistics,math
import numpy as np,torch
from torch.nn import functional as F
from rstar_marvel.observed_data import DATA_ROOT,SCHEMA,ObservedBank
from rstar_marvel.observed_refiner import ObservedMotionRefiner
from rstar_marvel.observed_inference import ObservedEnsemble
from rstar_marvel.observed_coarse import COARSE_SCHEMA,CoarseBank,CoarseObservedRefiner,sample_coarse_correction
from rstar_marvel.observed_aniso import ANISO_SCHEMA,AnisoBank,predict_aniso_grid,sample_aniso_correction
from rstar_marvel.phase_data_v2 import gpu_sample
from scripts.score_observed_coarse_combination import load_checkpoint
from scripts.cache_observed_parent import sha,check_provenance


def smooth(x,k):
    v=x[:,None].float();r=k//2
    for axis in range(3):
        pad=[0]*6;index=2*(2-axis);pad[index:index+2]=[r,r];kernel=[1]*3;kernel[axis]=k
        v=F.avg_pool3d(F.pad(v,tuple(pad),mode='replicate'),tuple(kernel),stride=1)
    return v[:,0]

@torch.no_grad()
def run(a):
    torch.set_num_threads(4);p=json.loads(a.provenance.read_text());check_provenance(p);sp=json.loads((DATA_ROOT/'scan_split.json').read_text());mods=[];motion=[]
    for path in a.fine:
        m,q=load_checkpoint(path,SCHEMA,p,sp,ObservedMotionRefiner);assert not q['smoke'] and q['train_ids']==sp['train'];mods.append(m);motion.append(q['motion'])
    fine=ObservedEnsemble(mods,motion,a.fine_weights).eval();old,op=load_checkpoint(a.coarse,COARSE_SCHEMA,p,sp,CoarseObservedRefiner);assert not op['smoke'] and op['train_ids']==sp['train']
    ck=torch.load(a.aniso,map_location='cpu',weights_only=True);ap=ck['protocol'];assert ap['schema']==ANISO_SCHEMA and not ap['smoke'] and ap['train_ids']==sp['train'];aniso=CoarseObservedRefiner(**ap['model_options']).cuda().eval();aniso.load_state_dict(ck['model']);del ck
    kernels=(3,7,15);rows={k:[] for k in kernels}
    for cid in sp['val']:
        bank=ObservedBank(a.banks/f'{cid}.h5',p);d=gpu_sample(CoarseBank(a.coarse_banks/f'{cid}.h5',p).load());parts=[]
        for j in range(0,len(bank.phases),2):
            ids=list(range(j,min(j+2,len(bank.phases))))
            with torch.autocast('cuda',dtype=torch.float16):q=old(d['parent'],d['sparse'],d['static'],ids,d['coords'])
            parts.append((q-d['parent'][ids]).float())
        od=torch.cat(parts);del d,parts;d=AnisoBank(a.aniso_banks/f'{cid}.h5',p).load();ad=predict_aniso_grid(aniso,gpu_sample({k:d[k] for k in ('parent','sparse','static','coords')}),target_batch=ap['targets'],core_z=ap['core_z'],halo_z=ap['halo_z']);del d
        rr={k:dict(case=cid,a=0.,b=[0.]*4,c=[[0.]*4 for _ in range(4)],n=0) for k in kernels}
        for o in bank.origins:
            s=gpu_sample(bank.resident(o));cs=s['center']
            for j in range(0,len(bank.phases),a.target_batch):
                ids=list(range(j,min(j+a.target_batch,len(bank.phases))));seq=(ids,*cs);base=s['parent'][seq];gt=s['target'][seq];roi=s['valid'][seq].bool()
                if not roi.any():continue
                with torch.autocast('cuda',dtype=torch.float16):pred,_=fine(s['parent'],s['sparse'],s['static'],s['spacing'],ids,s['coords'])
                df=(pred-s['parent'][ids]).float();r=(base-gt)[roi].float()*.02;x=sample_coarse_correction(od[ids],o,base.shape[-3:])[roi]*.02;y=sample_aniso_correction(ad[ids],o,base.shape[-3:])[roi]*.02
                for k in kernels:
                    lo=smooth(df,k);hi=df-lo;v=torch.stack((lo[(slice(None),*cs)][roi]*.02,hi[(slice(None),*cs)][roi]*.02,x,y));b=(v@r).double().tolist();c=(v@v.T).double().tolist();q=rr[k];q['a']+=float(r.square().sum());q['n']+=len(r)
                    for i in range(4):
                        q['b'][i]+=b[i]
                        for l in range(4):q['c'][i][l]+=c[i][l]
            bank._resident.pop(o,None)
        for k in kernels:rows[k].append(rr[k])
        print('FREQ SCORE',cid,flush=True)
    grid=np.array(list(itertools.product(np.arange(0,1.5+.0625,.125),repeat=4)),np.float64);inc=np.array([a.fine_scale,a.fine_scale,a.coarse_scale,a.aniso_scale]);grid=np.vstack((inc,grid));report={}
    for k,rs in rows.items():
        gg=[]
        for q in rs:
            b=np.array(q['b']);c=np.array(q['c']);e=q['a']+2*grid@b+np.einsum('bi,ij,bj->b',grid,c,grid);gg.append(10*np.log10(q['a']/np.maximum(e,1e-30)))
        g=np.mean(gg,axis=0);i=int(g.argmax());report[str(k)]={'scales':grid[i].tolist(),'gain_db':float(g[i]),'incumbent_gain_db':float(g[0]),'gain_over_incumbent_db':float(g[i]-g[0]),'rows':rs}
    result={'scope':'wide_validation_frequency_diagnostic_only','fine_sha256':[sha(x) for x in a.fine],'coarse_sha256':sha(a.coarse),'aniso_sha256':sha(a.aniso),'results':report};a.out.write_text(json.dumps(result,indent=2));print({k:{x:y for x,y in v.items() if x!='rows'} for k,v in report.items()},flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--provenance',type=Path,required=True);p.add_argument('--banks',type=Path,required=True);p.add_argument('--coarse-banks',type=Path,required=True);p.add_argument('--aniso-banks',type=Path,required=True);p.add_argument('--fine',type=Path,nargs='+',required=True);p.add_argument('--fine-weights',type=float,nargs='+',required=True);p.add_argument('--coarse',type=Path,required=True);p.add_argument('--aniso',type=Path,required=True);p.add_argument('--fine-scale',type=float,required=True);p.add_argument('--coarse-scale',type=float,required=True);p.add_argument('--aniso-scale',type=float,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--target-batch',type=int,default=4);run(p.parse_args())
