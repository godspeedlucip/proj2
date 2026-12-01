"""Prepare strict no-PAR train/val banks from observed pairs and frozen parent."""
import argparse,fcntl,json,os,shutil,time
from pathlib import Path
from rstar_marvel.observed_data import DATA_ROOT,ObservedScan,ObservedBank,write_observed_bank

def run(a):
    p=json.loads(a.provenance.read_text())
    split=json.loads((DATA_ROOT/'scan_split.json').read_text())
    a.out.mkdir(parents=True,exist_ok=True)
    cases=[(c,s) for s in ('val','train') for c in split[s]]
    for c,s in cases[a.part::a.parts]:
        path=a.out/f'{c}.h5'
        if path.is_file():
            b=ObservedBank(path,p)
            if b.cid!=c or b.split!=s or (s=='train' and len(b.origins)<a.count):raise ValueError('Existing bank mismatch')
            continue
        if shutil.disk_usage(a.out).free<15*1024**3:raise RuntimeError('Not enough disk for observation bank')
        st=time.monotonic();scan=ObservedScan(c,s,a.parent_cache)
        if scan.report['parent_sha256']!=p['checkpoint_sha256'] or scan.report['calibration_sha256']!=p['calibration_sha256']:raise ValueError('Parent mismatch')
        origins=scan.fixed if s=='val' else scan.training_bank(a.count)
        old=a.legacy_bank/f'{c}.h5' if a.legacy_bank else None
        print('PACK START',s,c,len(origins),flush=True)
        # Only observed arrays. If a prior crop archive can be reused, copying
        # allowed datasets is fast and does not load prohibited data.
        if not (old and old.is_file()):
            if s=='train':scan.preload(origins)
            else:
                for o in origins:scan.resident(o)
        write_observed_bank(scan,origins,path,legacy=old)
        b=ObservedBank(path,p)
        print('PACK DONE',c,round(path.stat().st_size/1e6,1),'MB',round(time.monotonic()-st,1),'s',flush=True)
        del scan,b
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--provenance',type=Path,required=True);p.add_argument('--parent-cache',type=Path,required=True)
    p.add_argument('--legacy-bank',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--count',type=int,default=24)
    p.add_argument('--part',type=int,default=0);p.add_argument('--parts',type=int,default=1)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/f'pack_{a.part}.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);(a.out/f'pack_{a.part}.pid').write_text(str(os.getpid()));run(a)
