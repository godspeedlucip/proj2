"""Production MARVEL data: no projection/PAR, phase contribution or calibration-polynomial arrays.

An already-computed frozen parent may be extracted from an older diagnostic
container. Only its independent parent dataset is ever read. Training uses
the new strict observation-only bank, which contains no diagnostic arrays.
"""
from __future__ import annotations
import json, random
from pathlib import Path
import h5py
import numpy as np
from .phase_data_v2 import DATA_ROOT,CORE,HALO,SCALE,crop_regions,coordinates,scan_loss_weights
from .observed_encoding import HALF_ENCODING,encode_image_half

SCHEMA='observed_reconstruction_v1_no_par'
FIELDS=('parent','sparse','static','target','valid')
PARENT_ONLY_ROOT=Path('/data2/liuyang/proj_2/rstar-marvel/observed_v3_20261201/parent')

class ObservedScan:
    def __init__(self,cid,split,parent_cache,source=DATA_ROOT):
        self.cid,self.split=cid,split
        self.source=Path(source)
        self.case=self.source/'cases'/cid/'paired.h5'
        self.parent_file=Path(parent_cache)/f'{cid}.h5'
        report=json.loads((Path(parent_cache)/f'{cid}.json').read_text())
        if report['case']!=cid or report['split']!=split:raise ValueError('Parent cache split mismatch')
        self.report={k:report[k] for k in ('case','split','parent_sha256','calibration_sha256','metrics')}
        with h5py.File(self.case,'r') as f:
            m=json.loads(f.attrs['metadata_json'])
            self.shape=tuple(f['prior'].shape)
            self.phases=tuple(map(int,m['phase_labels']))
            self.spacing=np.asarray(m['output_spacing_zyx_mm'],np.float32)
            if self.spacing.shape!=(3,) or (self.spacing<=0).any():raise ValueError('Invalid observed spacing')
            expected=(len(self.phases),*self.shape)
            if any(f[k].shape!=expected for k in ('cbct','target','valid_mask')):raise ValueError('Observed pair shape mismatch')
        with h5py.File(self.parent_file,'r') as f:
            if f['parent'].shape!=expected or f.attrs['case_id']!=cid or f.attrs['split']!=split:
                raise ValueError('Frozen parent shape/identity mismatch')
            if f.attrs['parent_sha256']!=report['parent_sha256'] or f.attrs['calibration_sha256']!=report['calibration_sha256']:
                raise ValueError('Frozen parent provenance mismatch')
            if float(f.attrs['normalization_scale'])!=SCALE:raise ValueError('Normalization mismatch')
        self.fixed=[]
        for p in sorted((self.source/'patch_cache'/cid).glob('patch_*')):
            self.fixed.append(tuple(json.loads((p/'cache.json').read_text())['origin_zyx']))
        self._resident={}
    def read(self,origin,core=CORE,halo=HALO):
        region,center=crop_regions(origin,self.shape,core,halo)
        seq=(slice(None),*region)
        with h5py.File(self.case,'r') as a,h5py.File(self.parent_file,'r') as b:
            v={'parent':np.asarray(b['parent'][seq],dtype=np.float32),
               'sparse':np.asarray(a['cbct'][seq],dtype=np.float32)/SCALE,
               'static':np.asarray(a['prior'][region],dtype=np.float32)/SCALE,
               'target':np.asarray(a['target'][seq],dtype=np.float32)/SCALE,
               'valid':np.asarray(a['valid_mask'][seq],dtype=bool)}
        v.update(spacing=self.spacing,coords=coordinates(region,self.shape),center=center,origin=tuple(origin))
        return v
    def resident(self,origin):
        origin=tuple(origin)
        if origin not in self._resident:self._resident[origin]=self.read(origin)
        return self._resident[origin]
    def full_arrays(self):
        with h5py.File(self.case,'r') as a,h5py.File(self.parent_file,'r') as b:
            return dict(parent=b['parent'][:].astype(np.float32),sparse=a['cbct'][:]/SCALE,
                        static=a['prior'][:]/SCALE,target=a['target'][:],valid=a['valid_mask'][:].astype(bool))
    def preload(self,origins):
        wanted=[tuple(o) for o in origins if tuple(o) not in self._resident]
        if not wanted:return
        arrays=self.full_arrays()
        for origin in wanted:
            region,center=crop_regions(origin,self.shape)
            seq=(slice(None),*region)
            v={k:np.array(arrays[k][seq],dtype=np.float32,order='C',copy=True) for k in ('parent','sparse','target')}
            v['target']/=SCALE
            v.update(static=np.array(arrays['static'][region],dtype=np.float32,order='C',copy=True),
                     valid=np.array(arrays['valid'][seq],dtype=bool,order='C',copy=True),
                     coords=coordinates(region,self.shape),spacing=self.spacing,center=center,origin=origin)
            self._resident[origin]=v
    def training_bank(self,count=24,seed=2026):
        if self.split!='train':raise ValueError('Only train scans provide sampled training crops')
        rng=random.Random(f'{seed}:{self.cid}:phasev2')
        origins=list(self.fixed)
        if len(origins)>=count:return tuple(origins[:count])
        with h5py.File(self.case,'r') as f:
            for _ in range(count*30):
                k=tuple(rng.randrange(max(1,n-c+1)) for n,c in zip(self.shape,CORE))
                if k in origins:continue
                p=tuple(slice(s,s+c) for s,c in zip(k,CORE))
                if np.asarray(f['valid_mask'][(0,*p)]).mean()<.5:continue
                origins.append(k)
                if len(origins)>=count:break
        if len(origins)!=count:raise ValueError('Insufficient valid crops')
        return tuple(origins)

def recipe(s):
    return dict(schema=SCHEMA,case=s.cid,split=s.split,shape=list(s.shape),core=list(CORE),halo=list(HALO),
                phases=list(s.phases),spacing=s.spacing.tolist(),scale=SCALE,fixed=[list(x) for x in s.fixed],
                parent_sha256=s.report['parent_sha256'],calibration_sha256=s.report['calibration_sha256'],
                baseline_mse=float(s.report['metrics']['mse']))

def write_observed_bank(s,origins,path,legacy=None):
    """Materialize observation-only bank, optionally copy permitted datasets
    from an earlier crop archive. Other datasets are neither opened nor copied.
    """
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    origins=[tuple(o) for o in origins]
    if not origins or len(set(origins))!=len(origins):raise ValueError('Invalid crop origins')
    temp=path.with_suffix('.partial')
    copied=False
    with h5py.File(temp,'w') as out:
        out.attrs['recipe']=json.dumps(recipe(s),sort_keys=True)
        out.create_dataset('origins',data=np.asarray(origins,np.int64))
        if legacy is not None and Path(legacy).is_file():
            with h5py.File(legacy,'r') as src:
                r=json.loads(src.attrs['recipe'])
                expected=recipe(s)
                keys=('case','split','shape','core','halo','parent_sha256','calibration_sha256','scale','spacing')
                if all(r.get(k)==expected[k] for k in keys) and np.array_equal(src['origins'][:],np.asarray(origins)):
                    # Explicit whitelist. No diagnostic data or calibration metadata enters the new bank.
                    for name in FIELDS:src.copy(name,out)
                    copied=True
        if not copied:
            first=s.resident(origins[0])
            for name in FIELDS:
                dtype='bool' if name=='valid' else ('float16' if name=='parent' and s.split=='train' else 'float32')
                shape=first[name].shape
                ds=out.create_dataset(name,shape=(len(origins),*shape),dtype=dtype,chunks=(1,*shape),compression='lzf')
                for i,o in enumerate(origins):
                    x=s.resident(o)[name];ds[i]=encode_image_half(x) if dtype=='float16' else x
        out.flush()
    temp.replace(path)

class ObservedBank:
    def __init__(self,path,provenance):
        self.path=Path(path);self._resident={}
        with h5py.File(self.path,'r') as f:
            r=json.loads(f.attrs['recipe'])
            if set(f)!=(set(FIELDS)|{'origins'}) or r.get('schema')!=SCHEMA:
                raise ValueError('Training requires a strict observation-only bank')
            if r['parent_sha256']!=provenance['checkpoint_sha256'] or r['calibration_sha256']!=provenance['calibration_sha256']:
                raise ValueError('Parent provenance mismatch')
            if r['scale']!=SCALE or r['core']!=list(CORE) or r['halo']!=list(HALO):raise ValueError('Crop protocol mismatch')
            self.recipe=r
            self.cid,self.split=r['case'],r['split']
            self.shape=tuple(r['shape']);self.phases=tuple(r['phases']);self.spacing=np.asarray(r['spacing'],np.float32)
            self.fixed=tuple(tuple(x) for x in r['fixed'])
            self.baseline_mse=r['baseline_mse']
            self.origins=tuple(tuple(x) for x in f['origins'][:])
            self.lookup={o:i for i,o in enumerate(self.origins)}
            if len(self.lookup)!=len(self.origins) or not set(self.fixed)<=set(self.origins):raise ValueError('Missing fixed crops')
    def _read(self,f,origin):
        i=self.lookup[origin];region,center=crop_regions(origin,self.shape)
        v={k:f[k][i].astype(bool if k=='valid' else np.float32,copy=False) for k in FIELDS}
        if self.recipe.get('encoding')==HALF_ENCODING and not all(np.isfinite(x).all() for x in v.values()):raise ValueError('Nonfinite checked-encoding resident crop')
        v.update(coords=coordinates(region,self.shape),spacing=self.spacing,center=center,origin=origin)
        return v
    def resident(self,origin):
        origin=tuple(origin)
        if origin not in self._resident:
            with h5py.File(self.path,'r') as f:self._resident[origin]=self._read(f,origin)
        return self._resident[origin]
    def preload(self,origins):
        with h5py.File(self.path,'r') as f:
            for origin in origins:
                origin=tuple(origin)
                if origin not in self._resident:self._resident[origin]=self._read(f,origin)

def flip_observed_xy(sample,flips):
    """Train-only coherent image/label reflection, preserving fixed physical ROI."""
    dims=[i-2 for i,v in enumerate(flips) if v]
    if not dims:return sample
    out=sample.copy();shape=sample['static'].shape;center=list(sample['center'])
    for k in (*FIELDS,'coords'):out[k]=sample[k].flip(dims)
    for d in dims:
        axis=3+d;s=center[axis];center[axis]=slice(shape[axis]-s.stop,shape[axis]-s.start)
    out['center']=tuple(center)
    return out

def crop_sampling_weights(bank,origins,hard_fraction):
    """Mixture of uniform and train-label baseline-error probabilities."""
    if not 0<=hard_fraction<=1:raise ValueError('Invalid hard sampling fraction')
    scores=[]
    for o in origins:
        s=bank.resident(o);core=(slice(None),*s['center'])
        roi=s['valid'][core]
        diff=(s['parent'][core]-s['target'][core])[roi]
        scores.append(float(np.sqrt(np.mean(diff**2))) if len(diff) else 0.)
    p=np.array(scores,np.float64);n=len(p)
    if not n:raise ValueError('Empty crop bank')
    if p.sum()<=0:p=np.ones(n)
    p/=p.sum()
    return ((1-hard_fraction)/n+hard_fraction*p).tolist()


def observed_scan_loss_weights(baseline_mse,power=1.):
    """Interpolate between scan-equal-dB and uniform-MSE training weights.

    This uses training-only baseline scores. Power zero avoids downweighting
    high-error scans; the historical default preserves the existing protocol.
    """
    if not np.isfinite(power) or not 0<=power<=1:raise ValueError('Scan weight power must be in [0,1]')
    return {k:v**power for k,v in scan_loss_weights(baseline_mse).items()}
