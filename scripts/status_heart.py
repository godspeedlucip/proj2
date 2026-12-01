"""Compact status report for a running/resumed heart_main MARVEL experiment."""
import json
from pathlib import Path
import statistics

ROOT=Path('/data2/liuyang/proj_2/rstar-marvel')

def read(path):return json.loads(path.read_text())

if __name__=='__main__':
    run=ROOT/'train'; status=run/'status.json'; log=ROOT/'logs/train.log'
    if not status.exists():
        print('Formal status absent');raise SystemExit(0)
    state=read(status);print('status',json.dumps(state))
    records=sorted(run.glob('epoch_*.json'))
    completed=[read(p) for p in records if int(p.stem.split('_')[-1])<=state['completed_epoch']]
    if completed:
        last=completed[-1]
        print('last_epoch',json.dumps({k:last.get(k) for k in ('epoch','stage','learning_rate','train_loss','validation_loss','train_scan_ids','validation_scan_ids')}))
        joint=[r for r in completed if r['stage']==2]
        for rs in (completed,joint):
            if rs:
                recent=rs[-min(30,len(rs)):]
                print('mean_recent',len(recent),*(round(statistics.mean(r[k] for r in recent),7) for k in ('train_loss','validation_loss')))
    ckpts=list((run/'checkpoints').glob('epoch_*.pt'))
    print('archived_checkpoints',len(ckpts),'bytes',sum(p.stat().st_size for p in ckpts))
    cache=ROOT/'data/patch_cache';bank_count=sum((p/'bank.json').exists() for p in cache.iterdir()) if cache.is_dir() else 0
    print('completed_patch_banks',bank_count,'/ 50 train+validation scans')
    if log.exists():
        print('recent_log:')
        for line in log.read_text().splitlines()[-8:]: print(line)
