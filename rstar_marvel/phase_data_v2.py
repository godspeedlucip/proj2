"""Read-only phase-cache crops with a fixed supervision core and spatial halo."""
from __future__ import annotations
import json
from pathlib import Path
import random
import numpy as np
import h5py
import torch

DATA_ROOT=Path('/data2/liuyang/proj_2/rstar-marvel/data')
CACHE_ROOT=Path('/data2/liuyang/proj_2/rstar-marvel/v2_20261201/cache')
CORE=(16,64,64)
HALO=(8,16,16)
SCALE=.02

def crop_regions(origin, full, core=CORE,halo=HALO):
    full=np.asarray(full);core=np.minimum(core,full);halo=np.asarray(halo);origin=np.asarray(origin)
    shape=np.minimum(core+2*halo,full)
    start=np.clip(origin-halo,0,full-shape)
    region=tuple(slice(int(a),int(a+n)) for a,n in zip(start,shape))
    center=tuple(slice(int(a),int(a+n)) for a,n in zip(origin-start,core))
    return region,center

def coordinates(region,shape):
    vectors=[(np.arange(s.start,s.stop,dtype=np.float32)/max(n-1,1))*2-1 for s,n in zip(region,shape)]
    return np.stack(np.meshgrid(*vectors,indexing='ij'),axis=0)

def cache_ready(cache,case):
    return (cache/f'{case}.h5').is_file() and (cache/f'{case}.json').is_file()

class PhaseScan:
    def __init__(self,cid,split,cache=CACHE_ROOT,source=DATA_ROOT):
        self.cid,self.split,self.cache,self.source=cid,split,Path(cache),Path(source)
        self.case=self.source/'cases'/cid/'paired.h5'
        self.derived=self.cache/f'{cid}.h5'
        report=json.loads((self.cache/f'{cid}.json').read_text())
        if report['case']!=cid or report['split']!=split:raise ValueError('Bad cache split')
        self.report=report
        with h5py.File(self.derived,'r') as f:
            self.shape=tuple(f['raw_fdk'].shape)
            self.phases=tuple(map(int,f.attrs['phases']))
            self.spacing=np.diag(np.array(json.loads(f.attrs['grid_json'])['affine'])[:3,:3]).astype(np.float32)
            self.coeffs=tuple(json.loads(f.attrs['calibration_json'])['coefficients'])
            n=np.array(f.attrs['phase_view_counts'],np.float32)
            self.fractions=n/n.sum()
        self.fixed=[]
        for path in sorted((self.source/'patch_cache'/cid).glob('patch_*')):
            self.fixed.append(tuple(json.loads((path/'cache.json').read_text())['origin_zyx']))
        self._resident={}
    def read(self,origin,core=CORE,halo=HALO):
        region,center=crop_regions(origin,self.shape,core,halo)
        seq=(slice(None),*region)
        with h5py.File(self.case,'r') as a,h5py.File(self.derived,'r') as b:
            v={
                'parent':np.ascontiguousarray(b['parent'][seq],dtype=np.float32),
                'sparse':np.ascontiguousarray(a['cbct'][seq],dtype=np.float32)/SCALE,
                'target':np.ascontiguousarray(a['target'][seq],dtype=np.float32)/SCALE,
                'static':np.ascontiguousarray(a['prior'][region],dtype=np.float32)/SCALE,
                'raw':np.ascontiguousarray(b['raw_fdk'][region],dtype=np.float32),
                'parts':np.ascontiguousarray(b['phase_contrib'][seq],dtype=np.float32),
                'valid':np.ascontiguousarray(a['valid_mask'][seq],dtype=bool),
                'coords':coordinates(region,self.shape),
                'fractions':self.fractions,'spacing':self.spacing,'coefficients':self.coeffs,
                'center':center,'origin':tuple(origin)}
        return v
    def fixed_patch(self,i):
        return self.resident(self.fixed[i])
    def resident(self,origin):
        origin=tuple(origin)
        if origin not in self._resident:self._resident[origin]=self.read(origin)
        return self._resident[origin]
    def preload(self,origins):
        """Sequentially read one scan, materialize its bounded crops, release full arrays."""
        wanted=[tuple(o) for o in origins if tuple(o) not in self._resident]
        if not wanted:return
        arrays=self.full_arrays()
        for origin in wanted:
            region,center=crop_regions(origin,self.shape)
            seq=(slice(None),*region)
            v={name:np.array(arrays[name][seq],dtype=np.float32,order='C',copy=True)
               for name in ('parent','sparse','target','parts')}
            v['target']/=SCALE
            v.update({name:np.array(arrays[name][region],dtype=np.float32,order='C',copy=True)
                      for name in ('static','raw')})
            v.update(valid=np.array(arrays['valid'][seq],dtype=bool,order='C',copy=True),
                     coords=coordinates(region,self.shape),fractions=self.fractions,
                     spacing=self.spacing,coefficients=self.coeffs,center=center,origin=origin)
            self._resident[origin]=v
        del arrays
    def training_bank(self,count=16,seed=2026):
        if self.split!='train':raise ValueError('Training bank must be from train scans')
        rng=random.Random(f'{seed}:{self.cid}:phasev2')
        origins=list(self.fixed)
        if len(origins)>=count:return tuple(origins[:count])
        # Draw from throughout the original scanner volume; test data never enter.
        with h5py.File(self.case,'r') as f:
            for _ in range(count*30):
                k=tuple(rng.randrange(max(1,n-c+1)) for n,c in zip(self.shape,CORE))
                if k in origins:continue
                p=tuple(slice(s,s+c) for s,c in zip(k,CORE))
                if np.asarray(f['valid_mask'][(0,*p)]).mean()<.5:continue
                origins.append(k)
                if len(origins)>=count:break
        return tuple(origins)
    def full_arrays(self):
        with h5py.File(self.case,'r') as a,h5py.File(self.derived,'r') as b:
            return dict(parent=b['parent'][:].astype(np.float32),sparse=a['cbct'][:]/SCALE,
                        target=a['target'][:],valid=a['valid_mask'][:].astype(bool),
                        static=a['prior'][:]/SCALE,raw=b['raw_fdk'][:],parts=b['phase_contrib'][:])

def gpu_sample(sample,device='cuda'):
    return {k:torch.as_tensor(v,device=device) if isinstance(v,np.ndarray) else v for k,v in sample.items()}

def input_args(sample,target_index):
    return (sample['parent'],sample['sparse'],sample['static'],sample['raw'],sample['parts'],sample['fractions'],
            sample['spacing'],sample['coefficients'],target_index,sample['coords'])

def fixed_target_roi(sample,t):
    mask=torch.zeros_like(sample['valid'][t])
    mask[sample['center']]=sample['valid'][t][sample['center']]
    return mask

def scan_loss_weights(baseline_mse):
    """Fixed inverse-baseline-MSE weights approximate scan-equal dB optimization.

    Weights derived only from training scan baselines, with clipped extremes.
    """
    if not baseline_mse or any(not np.isfinite(v) or v<=0 for v in baseline_mse.values()):
        raise ValueError('Finite positive baseline MSE per training scan is required')
    med=float(np.median(list(baseline_mse.values())))
    return {k:float(np.clip(med/v,.25,4.)) for k,v in baseline_mse.items()}

PACKED_ROOT=CACHE_ROOT.parent/'packed_banks'
_ARRAYS=('parent','sparse','target','parts','static','raw','valid')

def packed_recipe(scan):
    return dict(case=scan.cid,split=scan.split,shape=list(scan.shape),core=list(CORE),halo=list(HALO),
                parent_sha256=scan.report['parent_sha256'],calibration_sha256=scan.report['calibration_sha256'],
                scale=SCALE,spacing=scan.spacing.tolist(),coefficients=list(scan.coeffs),
                fractions=scan.fractions.tolist())

def write_packed_bank(scan,origins,path):
    """Write only owned deterministic halo crops; no loss-mask changes."""
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    origins=[tuple(o) for o in origins]
    if not origins or len(set(origins))!=len(origins):raise ValueError('Invalid packed bank origins')
    temp=path.with_suffix('.partial')
    with h5py.File(temp,'w') as f:
        f.attrs['recipe']=json.dumps(packed_recipe(scan),sort_keys=True)
        f.create_dataset('origins',data=np.asarray(origins,np.int64))
        first=scan.resident(origins[0])
        for name in _ARRAYS:
            dtype='bool' if name=='valid' else ('float16' if name=='parts' or (name=='parent' and scan.split=='train') else 'float32')
            shape=first[name].shape
            ds=f.create_dataset(name,shape=(len(origins),*shape),dtype=dtype,chunks=(1,*shape),compression='lzf')
            for i,o in enumerate(origins):ds[i]=scan.resident(o)[name]
        f.flush()
    temp.replace(path)

def load_packed_bank(scan,origins,path):
    """Load a provenance-bound train/val bank, preserving full-precision targets."""
    origins=[tuple(o) for o in origins]
    with h5py.File(path,'r') as f:
        if json.loads(f.attrs['recipe'])!=packed_recipe(scan):
            raise ValueError('Packed crop bank recipe/provenance mismatch')
        lookup={tuple(o):i for i,o in enumerate(f['origins'][:])}
        if not set(origins)<=set(lookup):raise ValueError('Requested crop missing from packed bank')
        for origin in origins:
            i=lookup[origin]
            region,center=crop_regions(origin,scan.shape)
            v={name:f[name][i].astype(bool if name=='valid' else np.float32,copy=False) for name in _ARRAYS}
            v.update(coords=coordinates(region,scan.shape),fractions=scan.fractions,spacing=scan.spacing,
                     coefficients=scan.coeffs,center=center,origin=origin)
            scan._resident[origin]=v
