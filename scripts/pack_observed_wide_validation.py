"""Deterministic spatially broad validation crops, independent of label errors.

The six original validation scans only. Preserve original fixed crops, add
uniform valid origins for more representative image-domain model screening.
"""
from __future__ import annotations
import argparse,fcntl,hashlib,json,os,shutil,time
from pathlib import Path
import h5py,numpy as np
from rstar_marvel.observed_data import DATA_ROOT,PARENT_ONLY_ROOT,ObservedScan,ObservedBank,write_observed_bank
from rstar_marvel.observed_aniso import ANISO_FACTOR,AnisoBank
from rstar_marvel.observed_encoding import HALF_ENCODING
from rstar_marvel.observed_sampling import choose_expanded_origins

def main(a):
    p=json.loads(a.provenance.read_text());sp=json.loads((DATA_ROOT/'scan_split.json').read_text());ids=sp['val'][a.part::a.parts]
    if a.limit:ids=ids[:a.limit]
    for c in ids:
        st=time.monotonic();old=ObservedBank(a.original_banks/f'{c}.h5',p);ab=AnisoBank(a.aniso_banks/f'{c}.h5',p)
        if old.split!='val' or ab.meta['split']!='val' or ab.meta.get('encoding')!=HALF_ENCODING:raise ValueError('Need corrected validation support only')
        with h5py.File(ab.path,'r') as f:
            weight=np.zeros(f['static'].shape,np.float32);t=len(ab.meta['phases'])
            for i in range(t):weight+=f['weight'][i].astype(np.float32)/(np.prod(ANISO_FACTOR)*t)
        # Error-independent uniform sampling; use geometry/valid support only.
        seed=int.from_bytes(hashlib.sha256(f'{a.seed}:{c}'.encode()).digest()[:8],'little');origins=choose_expanded_origins(old.shape,np.ones_like(weight),weight,old.origins,old.fixed,a.count,seed)
        path=a.out/f'{c}.h5'
        if path.exists():
            b=ObservedBank(path,p)
            if b.origins!=origins:raise ValueError('Existing wide validation origins differ')
        else:
            if shutil.disk_usage(a.out).free<15*1024**3:raise RuntimeError('Shared disk safety threshold')
            scan=ObservedScan(c,'val',PARENT_ONLY_ROOT);scan.preload(origins);write_observed_bank(scan,origins,path);b=ObservedBank(path,p)
        if b.fixed!=old.fixed or b.origins!=origins or b.split!='val':raise ValueError('Wide validation mismatch')
        print('WIDE VAL DONE',c,len(b.origins),round(path.stat().st_size/1e6,1),'MB',round(time.monotonic()-st,1),'s',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--provenance',type=Path,required=True);p.add_argument('--original-banks',type=Path,required=True);p.add_argument('--aniso-banks',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--count',type=int,default=20);p.add_argument('--seed',type=int,default=21026);p.add_argument('--parts',type=int,default=1);p.add_argument('--part',type=int,default=0);p.add_argument('--limit',type=int,default=0);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if not 0<=a.part<a.parts:raise ValueError('Invalid partition')
    with (a.out/f'pack_{a.parts}_{a.part}.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);(a.out/f'pack_{a.parts}_{a.part}.pid').write_text(str(os.getpid()));main(a)
