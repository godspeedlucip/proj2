"""A small image-domain residual corrector on a frozen MARVEL base.

The base is an already reconstructed volume, computed strictly from the three
observed image arrays and immutable validation-selected weights. No labels or
PAR are used to generate it. The additional network learns only an additive
correction, with exact identity initialization.
"""
from __future__ import annotations
import json
from pathlib import Path
from itertools import product
import h5py
import numpy as np
import torch
from torch import nn
from .observed_refiner import ResidualUNet,highpass
from .phase_data_v2 import CORE,HALO,crop_regions,coordinates
from .phase_inference_v2 import tile_origins

STACK_SCHEMA='observed_stacked_residual_v1_no_par'
STACK_CACHE_SCHEMA='observed_stacked_base_corrections_v1_no_par'

class StackedObservedRefiner(nn.Module):
    def __init__(self,width=16,max_residual=.15):
        super().__init__()
        if width<8 or not 0<max_residual<=.5:raise ValueError('Invalid stack architecture')
        self.max_residual=float(max_residual)
        self.common_net=ResidualUNet(17,max(8,width//2))
        self.phase_net=ResidualUNet(26,width)
    def forward(self,base,parent,sparse,static,targets,coords,*,return_shared=False):
        if base.ndim!=4 or base.shape!=parent.shape or base.shape!=sparse.shape or static.shape!=base.shape[1:] or coords.shape!=(3,*static.shape):raise ValueError('Invalid stacked observations')
        idx=torch.as_tensor(targets,device=base.device,dtype=torch.long);t=len(base)
        if t<2 or idx.ndim!=1 or not len(idx) or bool(((idx<0)|(idx>=t)).any()):raise ValueError('Invalid phase selection')
        base,parent,sparse,static,coords=(x.float() for x in (base,parent,sparse,static,coords))
        mb,mp,ms=(x.mean(0) for x in (base,parent,sparse))
        sb,sp,ss=((x.var(0,unbiased=False)+1e-8).sqrt() for x in (base,parent,sparse))
        def hp(x):return highpass(x[:,None])[:,0]
        common=torch.cat((torch.stack((mb,mp,ms,static,(mb-mp)*8,(ms-mb)*4,(static-mb)*4,sb*8,sp*8,ss*4,
                                      hp(mb[None])[0],hp(mp[None])[0],hp(ms[None])[0],hp(static[None])[0])),coords),0)[None]
        shared=self.max_residual*.5*torch.tanh(self.common_net(common)[0,0].float())
        b,p,s=base[idx],parent[idx],sparse[idx];st=static.expand_as(b);prev=(idx-1).clamp(0,t-1);nxt=(idx+1).clamp(0,t-1)
        rel=(2*idx.float()/max(t-1,1)-1)[:,None,None,None].expand_as(b)
        phase=torch.stack((b,p,s,st,(b-p)*8,(s-b)*4,(st-b)*4,(mb-b)*8,(mp-p)*8,(ms-s)*4,
                           sb.expand_as(b)*8,sp.expand_as(b)*8,ss.expand_as(b)*4,
                           (base[prev]-b)*8,(base[nxt]-b)*8,(sparse[prev]-s)*4,(sparse[nxt]-s)*4,rel,
                           hp(b),hp(p),hp(s),hp(st),shared.expand_as(b)*8),1)
        phase=torch.cat((phase,coords[None].expand(len(idx),*coords.shape)),1)
        pred=b+shared+self.max_residual*torch.tanh(self.phase_net(phase)[:,0].float())
        return (pred,shared) if return_shared else pred


def cache_recipe(bank,selection_sha256):
    return dict(schema=STACK_CACHE_SCHEMA,case=bank.cid,split=bank.split,selection_sha256=selection_sha256,
                origins=[[int(x) for x in o] for o in bank.origins],phases=[int(x) for x in bank.phases],full_shape=[int(x) for x in bank.shape],
                core=list(CORE),halo=list(HALO),context='single_halo_training_proxy')

class StackedBaseCache:
    """Independent image-only correction cache, bound to bank and base lock."""
    def __init__(self,path,bank,selection_sha256):
        self.path=Path(path);self._resident={};self.bank=bank
        with h5py.File(self.path,'r') as f:
            if set(f)!={'correction'} or json.loads(f.attrs['recipe'])!=cache_recipe(bank,selection_sha256):raise ValueError('Stack base cache provenance mismatch')
            region,_=crop_regions(bank.origins[0],bank.shape)
            expect=(len(bank.origins),len(bank.phases),*(q.stop-q.start for q in region))
            if f['correction'].shape!=expect or f['correction'].dtype!=np.float16:raise ValueError('Stack base cache geometry mismatch')
    def preload(self,origins):
        with h5py.File(self.path,'r') as f:
            for o in origins:
                o=tuple(o)
                if o not in self._resident:
                    x=np.asarray(f['correction'][self.bank.lookup[o]],np.float16)
                    if not np.isfinite(x).all():raise ValueError('Nonfinite stack cache')
                    self._resident[o]=x
    def correction(self,origin):
        o=tuple(origin)
        if o not in self._resident:self.preload([o])
        return self._resident[o].astype(np.float32)

@torch.no_grad()
def predict_stacked_volume(model,arrays,*,device='cuda',amp=True,core=CORE,halo=HALO,target_batch=4,shift_tta=False,progress=None):
    """Predict ADDITIVE normalized correction, preserving the frozen base."""
    if set(arrays)!={'base','parent','sparse','static'}:raise ValueError('Stack inference accepts observed images only')
    b,p,s,st=(arrays[k] for k in ('base','parent','sparse','static'))
    if b.ndim!=4 or p.shape!=b.shape or s.shape!=b.shape or st.shape!=b.shape[1:] or target_batch<1:raise ValueError('Invalid stacked observations')
    t,*shape=b.shape;core=tuple(min(k,n) for k,n in zip(core,shape));dev=torch.device(device)
    origins=list(tile_origins(shape,core,(0,0,0)))
    if shift_tta:
        ax=[sorted(set([0,n-c]+list(range(max(1,c//2),n-c+1,c)))) for n,c in zip(shape,core)]
        origins=list(dict.fromkeys(origins+list(product(*ax))))
    result=np.zeros(b.shape,np.float32);denom=np.zeros(shape,np.float32);model.eval()
    for i,o in enumerate(origins):
        region,center=crop_regions(o,shape,core,halo);dst=tuple(slice(a,a+n) for a,n in zip(o,core));seq=(slice(None),*region)
        x=[torch.as_tensor(np.asarray(v[seq],np.float32),device=dev) for v in (b,p,s)]
        prior=torch.as_tensor(np.asarray(st[region],np.float32),device=dev);coords=torch.as_tensor(coordinates(region,shape),device=dev)
        for j in range(0,t,target_batch):
            ids=list(range(j,min(t,j+target_batch)))
            with torch.autocast(dev.type,dtype=torch.float16,enabled=amp and dev.type=='cuda'):
                pred=model(*x,prior,ids,coords)
            d=(pred-x[0][ids])[(slice(None),*center)].float()
            if not torch.isfinite(d).all():raise FloatingPointError('Nonfinite stacked correction')
            result[(slice(j,j+len(ids)),*dst)]+=d.cpu().numpy()
        denom[dst]+=1
        if progress:progress(i+1,len(origins))
    if np.any(denom<=0):raise RuntimeError('Incomplete stack coverage')
    result/=denom[None]
    return result,dict(coverage=1.,tiles=len(origins),core_zyx=list(core),halo_zyx=list(halo),target_batch=target_batch,shift_tta=shift_tta)
