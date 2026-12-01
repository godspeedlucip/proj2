"""Backfill coarse features for original axial-only training scans, no duplicates."""
import argparse
from datetime import datetime
import fcntl
import os
from pathlib import Path
import subprocess,sys
import torch
from rstar4d.utils.io import atomic_json,read_json,read_jsonl,sha256
from rstar4d.training.checkpoint import load_checkpoint


def main(checkpoint,profiles,out,gpu):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=str(gpu) or not torch.cuda.is_available():raise RuntimeError('GPU visibility mismatch')
    ck=load_checkpoint(checkpoint,False);manifest=Path(ck['manifest']);rows=read_jsonl(manifest);train=sorted([r for r in rows if str(r['animal_id']) in ck['split']['train']],key=lambda r:r['case_id']);host=sha256(checkpoint)
    old=profiles/'train_part0';a=read_json(old/'protocol.json');old_ids={read_json(p)['case_id'] for p in (old/'cases').glob('*.json')}
    if len(train)!=44 or len(old_ids)!=5 or a['split']!='train' or a['checkpoint_sha256']!=host or a['manifest_sha256']!=sha256(manifest):raise ValueError('Unexpected original axial-only partition')
    indices=[i for i,r in enumerate(train) if r['case_id'] in old_ids];already=set()
    for folder in profiles.iterdir():
        if folder.is_dir() and (folder/'protocol.json').is_file():
            p=read_json(folder/'protocol.json')
            if p.get('coarse_block_zyx') and p['split']=='train':already.update(read_json(f)['case_id'] for f in (folder/'cases').glob('*.json'))
    if old_ids&already:raise ValueError('Original five already have coarse profiles in main root')
    out.mkdir(parents=True,exist_ok=True);logs=out/'logs';logs.mkdir(exist_ok=True)
    def publish(phase,**k):atomic_json(out/'workflow.json',{'phase':phase,'timestamp':datetime.now().astimezone().isoformat(timespec='seconds'),'pid':os.getpid(),'physical_gpu':gpu,**k})
    protocol={'host_sha256':host,'manifest_sha256':sha256(manifest),'split':'train','parts':44,'indices':indices,'case_ids':[train[i]['case_id'] for i in indices],'coarse_block_zyx':[4,16,16]}
    with (out/'workflow.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);(logs/'workflow.pid').write_text(f'{os.getpid()}\n')
        p=out/'backfill_protocol.json'
        if p.exists() and read_json(p)!=protocol:raise ValueError('Backfill protocol changed')
        atomic_json(p,protocol)
        try:
            for j,i in enumerate(indices):
                d=out/f'part_{i:02d}';d.mkdir(exist_ok=True);cid=train[i]['case_id'];case=d/'cases'/f'{cid}.json'
                def complete():
                    if not case.exists():return False
                    c=read_json(case);p=read_json(d/'protocol.json')
                    if c['case_id']!=cid or c['source_sha256']!=train[i]['sha256'] or c['checkpoint_sha256']!=host or p['case_ids']!=[cid] or p['coarse_block_zyx']!=[4,16,16] or sha256(d/c['coarse_profile'])!=c['coarse_sha256']:raise ValueError('Stale backfilled coarse artifact')
                    return True
                if not complete():
                    cmd=[sys.executable,'-B','-u','-m','validation.collect_axial_profiles_prefetch','--checkpoint',str(checkpoint),'--out',str(d),'--gpu',str(gpu),'--split','train','--parts','44','--part',str(i),'--tile-batch','1','--coarse-block','4','16','16']
                    with (logs/f'part_{i:02d}.log').open('a',buffering=1) as f:
                        proc=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT);publish('collecting',completed=j,total=len(indices),case_id=cid,child_pid=proc.pid)
                        if proc.wait()!=0:raise RuntimeError(f'Backfill failed for {cid}')
                    if not complete():raise ValueError('Backfill finished without artifact')
            publish('complete',completed=len(indices),total=len(indices))
        except BaseException as e:publish('failed',error=str(e));raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--profiles',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--gpu',type=int,required=True);a=p.parse_args();main(a.checkpoint,a.profiles,a.out,a.gpu)
