"""Prepare packed RAM-cache-ready crops as each full train/val cache completes."""
from pathlib import Path
import argparse,fcntl,json,os,shutil,time
from rstar_marvel.phase_data_v2 import DATA_ROOT,CACHE_ROOT,PACKED_ROOT,PhaseScan,cache_ready,write_packed_bank

def run(a):
    a.out.mkdir(parents=True,exist_ok=True)
    split=json.loads((DATA_ROOT/'scan_split.json').read_text())
    all_cases=[(c,s) for s in ('val','train') for c in split[s]]
    while True:
        pending=[(c,s) for c,s in all_cases if not (a.out/f'{c}.h5').exists()]
        if not pending:
            print('ALL PACKED',len(all_cases),flush=True);return
        ready=[(c,s) for c,s in pending if cache_ready(a.cache,c)]
        if not ready:
            if not a.wait:return
            print('WAIT',len(pending),'pending',flush=True)
            time.sleep(30);continue
        for c,s in ready:
            started=time.monotonic()
            if shutil.disk_usage(a.out).free<20*1024**3:raise RuntimeError('Insufficient space for new MARVEL packed bank')
            scan=PhaseScan(c,s,a.cache)
            origins=scan.fixed if s=='val' else scan.training_bank(a.count,a.seed)
            print('PACK START',c,s,len(origins),flush=True)
            if s=="train":scan.preload(origins)
            else:
                for origin in origins:scan.resident(origin)
            path=a.out/f'{c}.h5'
            write_packed_bank(scan,origins,path)
            del scan
            print('PACK DONE',c,round(path.stat().st_size/1e6),'MB',round(time.monotonic()-started,1),'s',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,default=CACHE_ROOT);p.add_argument('--out',type=Path,default=PACKED_ROOT)
    p.add_argument('--count',type=int,default=24);p.add_argument('--seed',type=int,default=2026);p.add_argument('--wait',action='store_true')
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/'pack.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);(a.out/'pack.pid').write_text(str(os.getpid()));run(a)
