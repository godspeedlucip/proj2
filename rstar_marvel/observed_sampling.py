"""Additional train-only image crops selected with a balanced error/coverage sampler."""
from __future__ import annotations
import json,shutil
from pathlib import Path
import h5py,numpy as np
from .observed_data import FIELDS,recipe,ObservedBank
from .observed_aniso import ANISO_FACTOR
from .phase_data_v2 import CORE,SCALE,crop_regions
from .observed_encoding import HALF_ENCODING,encode_image_half


def _integral(x):return np.pad(np.asarray(x,np.float64),((1,0),)*3).cumsum(0).cumsum(1).cumsum(2)

def _box_sum(i,a,b):
    z,y,x=a;Z,Y,X=b
    return i[Z,Y,X]-i[z,Y,X]-i[Z,y,X]-i[Z,Y,x]+i[z,y,X]+i[z,Y,x]+i[Z,y,x]-i[z,y,x]


def choose_expanded_origins(shape,error,weight,existing,fixed,count,seed,*,core=CORE,factor=ANISO_FACTOR):
    """Preserve fixed origins, sample disjoint new training origins only.

    Half of new locations come from a clipped high-error distribution and half
    uniformly from valid candidate locations. Error labels guide sampling only,
    not any model observation. All coordinates remain native physical grid.
    """
    shape=tuple(map(int,shape));core=tuple(min(int(c),n) for c,n in zip(core,shape));factor=tuple(factor);expected=tuple((n+k-1)//k for n,k in zip(shape,factor))
    if error.shape!=expected or weight.shape!=expected or count<len(fixed) or not np.isfinite(error).all() or not np.isfinite(weight).all():raise ValueError('Invalid sampling inputs')
    fixed=tuple(tuple(map(int,o)) for o in fixed);excluded={tuple(map(int,o)) for o in existing};rng=np.random.default_rng(seed);ei,wi=_integral(error),_integral(weight);cand=[];scores=[];seen=set(excluded)|set(fixed)
    for _ in range(max(4000,count*200)):
        o=tuple(int(rng.integers(0,n-c+1)) for n,c in zip(shape,core))
        if o in seen:continue
        seen.add(o);a=tuple(x//k for x,k in zip(o,factor));b=tuple((x+c+k-1)//k for x,c,k in zip(o,core,factor));w=_box_sum(wi,a,b)
        if w<.5*np.prod([y-x for x,y in zip(a,b)]):continue
        score=max(0.,_box_sum(ei,a,b)/max(w,1e-12));cand.append(o);scores.append(score)
    n=count-len(fixed)
    if len(cand)<n:raise ValueError('Insufficient new valid origins')
    scores=np.asarray(scores);cap=np.quantile(scores,.95);floor=max(np.quantile(scores,.25),1e-8);prob=np.sqrt(np.clip(scores,floor,max(cap,floor)))
    chosen=[];remaining=np.arange(len(cand));nh=n//2
    for j in range(n):
        # Avoid almost-identical new crops while maintaining diverse valid regions.
        if chosen:
            arr=np.asarray([cand[i] for i in remaining]);prev=np.asarray([cand[i] for i in chosen]);dist=np.max(np.abs(arr[:,None]-prev[None])/np.asarray(core),axis=2).min(1);pool=remaining[dist>=.25]
            if len(pool)<n-j:pool=remaining
        else:pool=remaining
        p=prob[pool] if j<nh else None
        if p is not None:p=p/p.sum()
        i=int(rng.choice(pool,p=p));chosen.append(i);remaining=remaining[remaining!=i]
    return fixed+tuple(cand[i] for i in chosen)


def write_expanded_bank(scan,origins,path,provenance,source_bank,*,seed,minimum_free=15*1024**3,arrays=None):
    """Compact train bank of new image crops; never copies projection/PAR data."""
    path=Path(path);origins=tuple(tuple(map(int,o)) for o in origins)
    if scan.split!='train' or source_bank.split!='train' or scan.cid!=source_bank.cid or not set(scan.fixed)<=set(origins) or len(set(origins))!=len(origins):raise ValueError('Invalid expanded train bank')
    if path.exists():
        b=ObservedBank(path,provenance)
        if b.origins!=origins or b.recipe.get('encoding')!=HALF_ENCODING:raise ValueError('Existing expanded origins or checked half encoding differ')
        return b
    if arrays is None:arrays=scan.full_arrays()
    if set(arrays)!=set(FIELDS) or arrays['static'].shape!=scan.shape or any(arrays[k].shape!=(len(scan.phases),*scan.shape) for k in ('parent','sparse','target','valid')):raise ValueError('Invalid full observed source')
    def sample(o):
        reg,_=crop_regions(o,scan.shape);seq=(slice(None),*reg)
        return dict(parent=arrays['parent'][seq],sparse=arrays['sparse'][seq],target=arrays['target'][seq]/SCALE,static=arrays['static'][reg],valid=arrays['valid'][seq])
    first=sample(origins[0]);reserve=sum(np.prod(first[k].shape)*(1 if k=='valid' else 2) for k in FIELDS)*len(origins)
    if shutil.disk_usage(path.parent).free<minimum_free+reserve:raise RuntimeError('Insufficient safe disk for expanded image bank')
    # Read the exact observed source for every crop, including fixed origins.
    # Explicit NumPy half encoding prevents HDF5 exponent-carry corruption.
    tmp=path.with_suffix('.partial');meta=recipe(scan);meta.update(sampling='balanced_new_train_error_uniform',sampling_seed=int(seed),encoding=HALF_ENCODING)
    with h5py.File(tmp,'w') as f:
        f.attrs['recipe']=json.dumps(meta,sort_keys=True);f.create_dataset('origins',data=np.asarray(origins,np.int64));ds={k:f.create_dataset(k,shape=(len(origins),*first[k].shape),dtype=np.bool_ if k=='valid' else np.float16,chunks=(1,*first[k].shape),compression='lzf') for k in FIELDS}
        for i,o in enumerate(origins):
            s=first if i==0 else sample(o)
            if not all(np.isfinite(s[k]).all() for k in FIELDS):raise ValueError('Nonfinite expanded crop')
            for k in FIELDS:ds[k][i]=s[k].astype(np.bool_,copy=False) if k=='valid' else encode_image_half(s[k])
        f.flush()
    tmp.replace(path);return ObservedBank(path,provenance)
