"""Verify whole-grid original time-window FDK reproduces existing crop cache."""
import argparse,json,time
from pathlib import Path
import numpy as np
from rstar_marvel.observed_data import DATA_ROOT,ObservedBank
from rstar_marvel.observed_time_windows import FullTimeWindowSource,TimeWindowBank
from rstar_marvel.phase_data_v2 import CORE

def compare(a,b):
    d=a.astype(np.float64)-b.astype(np.float64)
    return dict(relative_l2=float(np.linalg.norm(d.ravel())/max(np.linalg.norm(b.ravel()),1e-12)),max_abs=float(np.max(np.abs(d))))

def main(a):
    p=json.loads(a.provenance.read_text());sp=json.loads((DATA_ROOT/'scan_split.json').read_text())
    cid=a.case or sp['val'][0]
    if cid not in sp['val']:raise ValueError('Preflight validation only')
    scan=ObservedBank(a.banks/f'{cid}.h5',p);bank=TimeWindowBank(a.windows/f'{cid}.h5',scan,p);st=time.monotonic();src=FullTimeWindowSource(DATA_ROOT/'cases'/cid)
    print('FULL SOURCE',cid,src.shape,'seconds',time.monotonic()-st,flush=True)
    short,full=src.phase(a.phase,progress=lambda j,n:print('GROUP',j,n,'seconds',time.monotonic()-st,flush=True));rows=[]
    for o in scan.fixed:
        r=tuple(slice(x,x+n) for x,n in zip(o,CORE));seq=(slice(None),*r);v=bank.read(o)
        checks=dict(raw=compare(src.raw_full[r],v['raw_full']),short=compare(short[seq],v['short'][a.phase]),full=compare(full[seq],v['full'][a.phase]));rows.append(dict(origin=list(o),checks=checks));print(rows[-1],flush=True)
    ok=max(q['relative_l2'] for row in rows for q in row['checks'].values())<.003
    result=dict(case=cid,phase=a.phase,complete=True,parity_pass=ok,rows=rows,seconds=time.monotonic()-st,partition='contiguous_acquisition_time_only')
    a.out.write_text(json.dumps(result,indent=2));print('PARITY',ok,flush=True)
    if not ok:raise RuntimeError('Full-grid original-window parity failed')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--provenance',type=Path,required=True);p.add_argument('--banks',type=Path,required=True);p.add_argument('--windows',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--case');p.add_argument('--phase',type=int,default=0);main(p.parse_args())
