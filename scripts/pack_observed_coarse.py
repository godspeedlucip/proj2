"""Build full-field pooled observations, with no real PAR read or written."""
import argparse,fcntl,json,os,time
from pathlib import Path
from rstar_marvel.observed_data import DATA_ROOT,ObservedScan,PARENT_ONLY_ROOT
from rstar_marvel.observed_coarse import pack_coarse_bank

def main(a):
    p=json.loads(a.provenance.read_text());split=json.loads((DATA_ROOT/'scan_split.json').read_text())
    cases=[(c,s) for s in ('val','train') for c in split[s]]
    for i,(c,s) in enumerate(cases):
        path=a.out/f'{c}.h5';st=time.monotonic();print('PACK COARSE START',i+1,len(cases),s,c,flush=True)
        parent=PARENT_ONLY_ROOT if s=='val' else a.train_parent_cache
        scan=ObservedScan(c,s,parent);b=pack_coarse_bank(scan,path,p)
        if b.meta['case']!=c or b.meta['split']!=s:raise ValueError('Wrong coarse bank identity')
        print('PACK COARSE DONE',i+1,len(cases),c,round(path.stat().st_size/1e6,1),'MB',round(time.monotonic()-st,1),'s',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--provenance',type=Path,required=True);p.add_argument('--train-parent-cache',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/'pack.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);(a.out/'pack.pid').write_text(str(os.getpid()));main(a)
