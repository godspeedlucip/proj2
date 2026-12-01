"""Create compact (4,2,2)-pooled observation-only train/val banks."""
from __future__ import annotations
import argparse,fcntl,json,os,time
from pathlib import Path
from rstar_marvel.observed_data import DATA_ROOT,ObservedScan,PARENT_ONLY_ROOT
from rstar_marvel.phase_data_v2 import CACHE_ROOT
from rstar_marvel.observed_aniso import pack_aniso_bank


def main(a):
    p=json.loads(a.provenance.read_text());sp=json.loads((DATA_ROOT/'scan_split.json').read_text());ids=[(c,s) for s in ('val','train') for c in sp[s]][a.part::a.parts]
    if a.limit:ids=ids[:a.limit]
    for c,s in ids:
        st=time.monotonic();scan=ObservedScan(c,s,PARENT_ONLY_ROOT if s=='val' else a.train_parent_cache);path=a.out/f'{c}.h5';b=pack_aniso_bank(scan,path,p,minimum_free=int(a.minimum_free_gib*1024**3))
        if b.meta['case']!=c or b.meta['split']!=s:raise ValueError('Wrong bank identity')
        print('ANISO PACK DONE',s,c,round(path.stat().st_size/1e6,1),'MB',round(time.monotonic()-st,1),'s',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--provenance',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--train-parent-cache',type=Path,default=CACHE_ROOT);p.add_argument('--part',type=int,default=0);p.add_argument('--parts',type=int,default=1);p.add_argument('--limit',type=int,default=0);p.add_argument('--minimum-free-gib',type=float,default=5.);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if not 0<=a.part<a.parts or a.minimum_free_gib<4:raise ValueError('Invalid safe packing bounds')
    with (a.out/f'pack_{a.parts}_{a.part}.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);(a.out/f'pack_{a.parts}_{a.part}.pid').write_text(str(os.getpid()));main(a)
