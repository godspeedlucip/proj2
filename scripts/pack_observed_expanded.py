"""Build distinct balanced training crops using train-label error for sampling only."""
from __future__ import annotations
import argparse,fcntl,hashlib,json,os,time
from pathlib import Path
import h5py,numpy as np
from rstar_marvel.observed_data import DATA_ROOT,ObservedScan,ObservedBank,PARENT_ONLY_ROOT
from rstar_marvel.observed_aniso import ANISO_FACTOR,AnisoBank,pack_aniso_bank
from rstar_marvel.observed_encoding import HALF_ENCODING,encode_image_half
from rstar_marvel.observed_sampling import choose_expanded_origins,write_expanded_bank
from rstar_marvel.phase_data_v2 import CACHE_ROOT,crop_regions


def main(a):
    p=json.loads(a.provenance.read_text());sp=json.loads((DATA_ROOT/'scan_split.json').read_text())
    if a.part==0:
        for c in sp['val']:
            src=(a.original_banks/f'{c}.h5').resolve();dst=a.out/f'{c}.h5'
            b=ObservedBank(src,p)
            if b.split!='val':raise ValueError('Wrong validation bank')
            if not dst.exists():dst.symlink_to(src)
            if dst.resolve()!=src:raise ValueError('Validation crop identity changed')
    if a.corrected_aniso_out:
        a.corrected_aniso_out.mkdir(parents=True,exist_ok=True)
        for c in sp['val'][a.part::a.parts]:
            st=time.monotonic();v=ObservedScan(c,'val',PARENT_ONLY_ROOT);ab=pack_aniso_bank(v,a.corrected_aniso_out/f'{c}.h5',p,minimum_free=int(a.minimum_free_gib*1024**3));print('CORRECTED ANISO VAL',c,round(time.monotonic()-st,1),'s',flush=True)
    ids=sp['train'][a.part::a.parts]
    if a.limit:ids=ids[:a.limit]
    for c in ids:
        st=time.monotonic();old=ObservedBank(a.original_banks/f'{c}.h5',p);scan=ObservedScan(c,'train',a.parent_cache);path=a.out/f'{c}.h5';arrays=None
        if a.corrected_aniso_out:
            ap=a.corrected_aniso_out/f'{c}.h5'
            if not ap.exists() or not path.exists():arrays=scan.full_arrays()
            ab=pack_aniso_bank(scan,ap,p,minimum_free=int(a.minimum_free_gib*1024**3),arrays=arrays)
            if arrays is not None:
                # Audit the original fine parent bank against the exact source
                # while its full observed image is already resident. The old
                # cache remains read-only, regardless of the result.
                n=bad=0;maximum=0.
                with h5py.File(old.path,'r') as f:
                    for i,o in enumerate(old.origins):
                        reg,_=crop_regions(o,scan.shape);raw=arrays['parent'][(slice(None),*reg)];stored=f['parent'][i];expected=encode_image_half(raw) if stored.dtype==np.float16 else raw.astype(stored.dtype,copy=False);n+=stored.size;bad+=int((stored!=expected).sum());maximum=max(maximum,float(np.max(np.abs(stored.astype(np.float32)-expected.astype(np.float32)))))
                q=a.out/f'{c}.original_parent_audit.json';q.write_text(json.dumps(dict(case=c,voxels=n,unequal=bad,max_normalized_error=maximum),indent=2));print('ORIGINAL PARENT AUDIT',c,bad,n,maximum,flush=True)
        else:ab=AnisoBank(a.aniso_banks/f'{c}.h5',p)
        if old.cid!=c or old.split!='train' or ab.meta['case']!=c or ab.meta['split']!='train':raise ValueError('Wrong training sampling source')
        if ab.meta.get('encoding')!=HALF_ENCODING:raise ValueError('Unchecked half-encoded sampling source')
        with h5py.File(ab.path,'r') as f:
            error=np.zeros(f['static'].shape,np.float32);weight=np.zeros_like(error);t=len(ab.meta['phases'])
            for i in range(t):
                w=f['weight'][i].astype(np.float32)/np.prod(ANISO_FACTOR);r=f['residual'][i].astype(np.float32);error+=r*r*w/t;weight+=w/t
        seed=int.from_bytes(hashlib.sha256(f'{a.seed}:{c}'.encode()).digest()[:8],'little');origins=choose_expanded_origins(old.shape,error,weight,old.origins,old.fixed,a.count,seed)
        b=write_expanded_bank(scan,origins,path,p,old,seed=seed,minimum_free=int(a.minimum_free_gib*1024**3),arrays=arrays)
        if (set(b.origins)-set(old.fixed)) & set(old.origins):raise ValueError('Expanded origins overlap original bank')
        print('EXPANDED PACK DONE',c,len(b.origins),'new',len(set(b.origins)-set(old.origins)),round(path.stat().st_size/1e6,1),'MB',round(time.monotonic()-st,1),'s',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--provenance',type=Path,required=True);p.add_argument('--original-banks',type=Path,required=True);p.add_argument('--aniso-banks',type=Path,required=True);p.add_argument('--corrected-aniso-out',type=Path);p.add_argument('--parent-cache',type=Path,default=CACHE_ROOT);p.add_argument('--out',type=Path,required=True);p.add_argument('--count',type=int,default=24);p.add_argument('--seed',type=int,default=18026);p.add_argument('--parts',type=int,default=1);p.add_argument('--part',type=int,default=0);p.add_argument('--limit',type=int,default=0);p.add_argument('--minimum-free-gib',type=float,default=15.);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if not 0<=a.part<a.parts or a.minimum_free_gib<10:raise ValueError('Bad packing settings')
    with (a.out/f'pack_{a.parts}_{a.part}.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);(a.out/f'pack_{a.parts}_{a.part}.pid').write_text(str(os.getpid()));main(a)
