"""Train-only label registration target packer; no validation or PAR read."""
import argparse,fcntl,json,os,random,time
from pathlib import Path
import h5py
import numpy as np
import torch
from rstar_marvel.observed_data import DATA_ROOT,SCHEMA,ObservedBank
from rstar_marvel.observed_motion_labels import MOTION_LABEL_SCHEMA,MotionLabelBank
from rstar_marvel.phase_data_v2 import gpu_sample,fixed_target_roi
from scripts.diagnose_observed_alignment_ceiling import oracle_register

def main(a):
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    torch.set_num_threads(4);p=json.loads(a.provenance.read_text());split=json.loads((DATA_ROOT/'scan_split.json').read_text());train=split['train']
    for i,cid in enumerate(train[a.part::a.parts]):
        scan=ObservedBank(a.banks/f'{cid}.h5',p)
        if scan.split!='train' or scan.cid!=cid:raise ValueError('Not train scan')
        path=a.out/f'{cid}.h5'
        if path.exists():MotionLabelBank(path,scan,p);continue
        rng=random.Random(f'{a.seed}:{cid}');orig=list(scan.origins);origins=orig[:2]+rng.sample(orig[2:],max(0,min(a.count,len(orig))-2));origins=origins[:a.count]
        ids=[];fields=[];diag=[];st=time.monotonic()
        for o in origins:
            s=gpu_sample(scan.resident(o));t=len(scan.phases);ts=sorted(rng.sample(range(t),min(t,a.targets)))
            roi=torch.stack([fixed_target_roi(s,q) for q in ts])
            if not roi.any():raise ValueError('Empty train ROI')
            grid,supp,before,after,mean,maxd,raw=oracle_register(s['target'],ts,s['spacing'],roi,a.steps,a.max_mm,return_control=True)
            fields.append(raw.cpu().numpy().astype(np.float16));ids.append(ts);diag.append((before,after,mean,maxd))
            scan._resident.pop(o,None);del s,roi,grid,supp,raw
        meta=dict(schema=MOTION_LABEL_SCHEMA,source_schema=SCHEMA,split='train',case=cid,phases=list(scan.phases),parent_sha256=p['checkpoint_sha256'],calibration_sha256=p['calibration_sha256'],steps=a.steps,max_mm=a.max_mm,seed=a.seed,source='existing_train_GT_images_only',diagnostic_summary=np.mean(diag,axis=0).tolist())
        temp=path.with_suffix('.partial')
        with h5py.File(temp,'w') as f:
            f.attrs['recipe']=json.dumps(meta,sort_keys=True);f.create_dataset('origins',data=np.asarray(origins,np.int64));f.create_dataset('targets',data=np.asarray(ids,np.int64));f.create_dataset('control',data=np.stack(fields),compression='lzf')
        temp.replace(path);MotionLabelBank(path,scan,p);print('PACK LABELS',i+1,cid,len(origins),len(ids[0]),'alignment',meta['diagnostic_summary'],'seconds',round(time.monotonic()-st,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--provenance',type=Path,required=True);p.add_argument('--banks',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--count',type=int,default=8);p.add_argument('--targets',type=int,default=3);p.add_argument('--steps',type=int,default=35);p.add_argument('--max-mm',type=float,default=4.);p.add_argument('--seed',type=int,default=5026);p.add_argument('--part',type=int,default=0);p.add_argument('--parts',type=int,default=1);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/f'pack_{a.part}.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);(a.out/f'pack_{a.part}.pid').write_text(str(os.getpid()));main(a)
