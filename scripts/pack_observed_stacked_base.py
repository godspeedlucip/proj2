"""Cache frozen image-only MARVEL base predictions for train/validation crops.

Never reads test cases. Cache contains only an additive predicted correction
and binds its shape/order to the original strict observation bank and base lock.
"""
from __future__ import annotations
import argparse,json,os,time,fcntl
from pathlib import Path
import h5py,numpy as np,torch
from rstar_marvel.observed_data import DATA_ROOT,SCHEMA,ObservedBank
from rstar_marvel.observed_coarse import COARSE_SCHEMA,CoarseBank,CoarseObservedRefiner,sample_coarse_correction
from rstar_marvel.observed_refiner import ObservedMotionRefiner
from rstar_marvel.observed_inference import ObservedEnsemble
from rstar_marvel.observed_stacked import StackedBaseCache,cache_recipe
from rstar_marvel.phase_data_v2 import gpu_sample,crop_regions
from scripts.cache_observed_parent import sha,check_provenance
from scripts.score_observed_coarse_combination import load_checkpoint

@torch.no_grad()
def run(a):
    torch.set_num_threads(3)
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    p=json.loads(a.provenance.read_text());check_provenance(p);split=json.loads((DATA_ROOT/'scan_split.json').read_text())
    selection=json.loads(a.selection.read_text());selection_sha=sha(a.selection);lock=selection['lock'];paths=list(map(Path,selection['checkpoints']))
    if len(paths)!=4 or [sha(x) for x in paths]!=[lock['checkpoint_sha256'],*lock['ensemble_sha256'],lock['coarse_checkpoint_sha256']] or lock['parent_sha256']!=p['checkpoint_sha256'] or lock['calibration_sha256']!=p['calibration_sha256']:raise ValueError('Invalid frozen base lock')
    models=[];motions=[]
    for path in paths[:3]:
        m,q=load_checkpoint(path,SCHEMA,p,split,ObservedMotionRefiner)
        if q['smoke'] or q['train_ids']!=split['train']:raise ValueError('Full-training base required')
        models.append(m);motions.append(q['motion'])
    fine=ObservedEnsemble(models,motions,lock['ensemble_weights']).eval()
    coarse,cp=load_checkpoint(paths[3],COARSE_SCHEMA,p,split,CoarseObservedRefiner)
    if cp['smoke'] or cp['train_ids']!=split['train']:raise ValueError('Full-training coarse base required')
    ids=[(c,s) for s in ('val','train') for c in split[s]][a.part::a.parts]
    if a.limit:ids=ids[:a.limit]
    for c,sp in ids:
        st=time.monotonic();bank=ObservedBank(a.banks/f'{c}.h5',p);cb=CoarseBank(a.coarse_banks/f'{c}.h5',p)
        if bank.split!=sp or cb.meta['split']!=sp or bank.cid!=c or cb.meta['case']!=c:raise ValueError('Unexpected bank split')
        path=a.out/f'{c}.h5';recipe=cache_recipe(bank,selection_sha)
        if path.exists():StackedBaseCache(path,bank,selection_sha);print('STACK SKIP',c,flush=True);continue
        d=gpu_sample(cb.load());coarse_parts=[]
        for j in range(0,len(bank.phases),lock['coarse_target_batch']):
            targets=list(range(j,min(j+lock['coarse_target_batch'],len(bank.phases))))
            with torch.autocast('cuda',dtype=torch.float16):out=coarse(d['parent'],d['sparse'],d['static'],targets,d['coords'])
            coarse_parts.append((out-d['parent'][targets]).float())
        coarse_delta=torch.cat(coarse_parts);del d,coarse_parts
        tmp=path.with_suffix('.partial');region,_=crop_regions(bank.origins[0],bank.shape);shape=tuple(s.stop-s.start for s in region)
        with h5py.File(tmp,'w') as f:
            f.attrs['recipe']=json.dumps(recipe,sort_keys=True)
            ds=f.create_dataset('correction',shape=(len(bank.origins),len(bank.phases),*shape),dtype='float16',chunks=(1,len(bank.phases),*shape),compression='lzf')
            for i,o in enumerate(bank.origins):
                s=gpu_sample(bank.resident(o));region,_=crop_regions(o,bank.shape);start=tuple(x.start for x in region);chunks=[]
                for j in range(0,len(bank.phases),lock['target_batch']):
                    tid=list(range(j,min(j+lock['target_batch'],len(bank.phases))))
                    with torch.autocast('cuda',dtype=torch.float16):pred,_=fine(s['parent'],s['sparse'],s['static'],s['spacing'],tid,s['coords'])
                    cd=sample_coarse_correction(coarse_delta[tid],start,shape)
                    corr=lock['residual_scale']*(pred-s['parent'][tid])+lock['coarse_scale']*cd
                    if not torch.isfinite(corr).all():raise FloatingPointError('Nonfinite frozen base')
                    chunks.append(corr.half().cpu().numpy())
                ds[i]=np.concatenate(chunks);bank._resident.pop(tuple(o),None);del s,chunks
            f.flush()
        os.replace(tmp,path);StackedBaseCache(path,bank,selection_sha)
        print('STACK PACK DONE',sp,c,len(bank.origins),round(path.stat().st_size/1e6,1),'MB',round(time.monotonic()-st,1),'s',flush=True)
        del bank,coarse_delta
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--provenance',type=Path,required=True);a.add_argument('--selection',type=Path,required=True);a.add_argument('--banks',type=Path,required=True);a.add_argument('--coarse-banks',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--part',type=int,default=0);a.add_argument('--parts',type=int,default=1);a.add_argument('--limit',type=int,default=0);a=a.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if not 0<=a.part<a.parts:raise ValueError('Invalid part')
    with (a.out/f'pack_{a.parts}_{a.part}.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);(a.out/f'pack_{a.parts}_{a.part}.pid').write_text(str(os.getpid()));run(a)
