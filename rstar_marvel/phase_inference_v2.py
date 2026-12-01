"""Whole-volume inference with training-matched halo and core reconstruction."""
from itertools import product
import numpy as np
import torch
from .phase_data_v2 import CORE,HALO,crop_regions,coordinates,gpu_sample,input_args

def tile_origins(shape,core,overlap):
    if len(shape)!=3 or len(core)!=3 or len(overlap)!=3:raise ValueError('Need ZYX geometry')
    all_starts=[]
    for n,k,o in zip(shape,core,overlap):
        if k<1 or not 0<=o<k or n<1:raise ValueError('Bad tile geometry')
        if k>=n:all_starts.append([0]);continue
        pos=list(range(0,n-k+1,k-o))
        if pos[-1]!=n-k:pos.append(n-k)
        all_starts.append(pos)
    return product(*all_starts)

@torch.no_grad()
def predict_volume_v2(model,arrays,fractions,spacing,coefficients,*,core=CORE,halo=HALO,overlap=(0,0,0),
                      device='cuda',amp=True,motion=True,refine=True,progress=None):
    """Only observed arrays accepted. Blend residuals so identity is exact.

    GT or masks are never used by this procedure.
    """
    if set(arrays)!= {'parent','sparse','static','raw','parts'}:
        raise ValueError('Inference needs only the five observed input arrays')
    parent=arrays['parent']
    if parent.ndim!=4 or arrays['sparse'].shape!=parent.shape or arrays['parts'].shape!=parent.shape:
        raise ValueError('Expected phase sequences on the same grid')
    t,*shape=parent.shape
    if arrays['static'].shape!=tuple(shape) or arrays['raw'].shape!=tuple(shape):
        raise ValueError('Static or raw FDK geometry mismatch')
    core=tuple(min(k,n) for k,n in zip(core,shape))
    overlap=tuple(min(o,k-1) for o,k in zip(overlap,core))
    origins=list(tile_origins(shape,core,overlap))
    result=np.zeros(parent.shape,np.float32)
    denom=np.zeros(shape,np.float32)
    support_sum=0;support_count=0.
    weights=np.ones(core,np.float32)
    # Only overlap near core borders. Uniform blending suffices because the halo is
    # discarded. The same core/halo can be used at train and inference.
    model.eval()
    dev=torch.device(device)
    for i,origin in enumerate(origins):
        region,center=crop_regions(origin,shape,core,halo)
        dst=tuple(slice(a,a+n) for a,n in zip(origin,core))
        seq=(slice(None),*region)
        sample=gpu_sample({'parent':np.asarray(parent[seq],dtype=np.float32),
                           'sparse':np.asarray(arrays['sparse'][seq],dtype=np.float32),
                           'parts':np.asarray(arrays['parts'][seq],dtype=np.float32),
                           'static':np.asarray(arrays['static'][region],dtype=np.float32),
                           'raw':np.asarray(arrays['raw'][region],dtype=np.float32),
                           'coords':coordinates(region,shape),'fractions':np.asarray(fractions,np.float32),
                           'spacing':np.asarray(spacing,np.float32),'coefficients':coefficients},dev)
        for p in range(t):
            with torch.autocast(dev.type,dtype=torch.float16,enabled=amp and dev.type=='cuda'):
                new,aux=model(*input_args(sample,p),motion=motion,refine=refine)
            delta=(new[center]-sample['parent'][p][center]).float()
            if not bool(torch.isfinite(delta).all()):raise FloatingPointError('Nonfinite MARVEL correction')
            result[(p,*dst)]+=delta.cpu().numpy()*weights
            support=aux['support'][center]
            support_sum+=int(support.sum())
            support_count+=support.numel()
        denom[dst]+=weights
        if progress is not None:progress(i+1,len(origins))
    if np.any(denom<=0):raise RuntimeError('Incomplete MARVEL volume coverage')
    np.divide(result,denom[None],out=result)
    result+=parent
    return result,{'coverage':support_sum/support_count,'tiles':len(origins),'core_zyx':list(core),'halo_zyx':list(halo),
                   'overlap_zyx':list(overlap)}
