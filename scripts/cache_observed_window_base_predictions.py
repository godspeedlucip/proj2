"""Independent frozen base predictions for original/extra train cores, no labels input."""
import argparse,fcntl,json,os,random,time
from pathlib import Path
import numpy as np
import torch
from rstar_marvel.observed_data import DATA_ROOT,ObservedBank
from rstar_marvel.phase_data_v2 import CORE,gpu_sample
from scripts.train_observed_time_windows import load_base,base_cache_key

def extra_selection(b,count,targets,seed):
    pool=[o for o in b.origins if o not in b.fixed];rng=random.Random(f'{seed}:{b.cid}');origins=tuple(rng.sample(pool,min(count,len(pool))))
    t=len(b.phases);edges=[round(j*t/targets) for j in range(targets+1)];ids=tuple(rng.randrange(edges[j],edges[j+1]) for j in range(targets));return origins,ids

@torch.no_grad()
def main(a):
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    torch.set_num_threads(4);p=json.loads(a.provenance.read_text());sp=json.loads((DATA_ROOT/'scan_split.json').read_text());base,records=load_base(a.base_checkpoints,p,sp,weights=a.base_weights)
    weights='equal' if a.base_weights is None else list(base.weights);key=base_cache_key(records,weights,a.base_target_batch,1.,p['checkpoint_sha256']);root=a.out/key;root.mkdir(parents=True,exist_ok=True)
    for split in ('train','val'):
        cases=sp[split][a.part::a.parts]
        for i,cid in enumerate(cases):
            st=time.monotonic();b=ObservedBank(a.banks/f'{cid}.h5',p)
            if b.split!=split or b.cid!=cid:raise ValueError('Wrong scan split')
            jobs=[(o,tuple(range(len(b.phases)))) for o in b.fixed]
            if split=='train':
                oo,ids=extra_selection(b,a.count,a.targets,a.seed);jobs.extend((o,ids) for o in oo)
            dest=root/cid;dest.mkdir(parents=True,exist_ok=True)
            for o,targets in jobs:
                path=dest/('_'.join(map(str,o))+'__'+'_'.join(map(str,targets))+'.npz')
                if path.exists():
                    with np.load(path,allow_pickle=False) as f:
                        if set(f)!={'base','origin','targets'} or tuple(f['origin'])!=o or tuple(f['targets'])!=targets or f['base'].shape!=(len(targets),*CORE) or not np.isfinite(f['base']).all():raise ValueError('Bad frozen base cache')
                    continue
                s=b.resident(o);g=gpu_sample(s);cs=s['center'];preds=[]
                for j in range(0,len(targets),a.base_target_batch):
                    ids=list(targets[j:j+a.base_target_batch])
                    with torch.autocast('cuda',dtype=torch.float16):pred,_=base(g['parent'],g['sparse'],g['static'],g['spacing'],ids,g['coords'])
                    preds.append(pred[(slice(None),*cs)].cpu().numpy().astype(np.float32,copy=False))
                q=np.concatenate(preds)
                if not np.isfinite(q).all():raise ValueError('Nonfinite base prediction')
                tmp=path.with_suffix('.tmp.npz');np.savez(tmp,base=q,origin=np.asarray(o),targets=np.asarray(targets));tmp.replace(path);b._resident.pop(o,None);del s,g,pred,q
            print('CACHE WINDOW BASE',split,i+1,len(cases),cid,len(jobs),'seconds',round(time.monotonic()-st,1),flush=True)
    print('COMPLETE',key,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--provenance',type=Path,required=True);p.add_argument('--banks',type=Path,required=True);p.add_argument('--base-checkpoints',type=Path,nargs='+',required=True);p.add_argument('--base-weights',type=float,nargs='+');p.add_argument('--base-target-batch',type=int,default=4);p.add_argument('--out',type=Path,required=True);p.add_argument('--count',type=int,default=8);p.add_argument('--targets',type=int,default=4);p.add_argument('--seed',type=int,default=7026);p.add_argument('--parts',type=int,default=1);p.add_argument('--part',type=int,default=0);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if not 0<=a.part<a.parts:raise ValueError('Invalid cache partition')
    with (a.out/f'cache_{a.part}.lock').open('a') as f:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);(a.out/f'cache_{a.part}.pid').write_text(str(os.getpid()));main(a)
