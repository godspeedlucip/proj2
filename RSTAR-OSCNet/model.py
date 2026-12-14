"""Full OSCNet applied once to the static prior before unmodified RSTAR4D."""
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
import torch
from torch import nn
from upstream.oscnet import OSCNet

HOME = Path(__file__).resolve().parent
DEFAULT_RSTAR = HOME.parent if (HOME.parent/'rstar4d').is_dir() else HOME.parent/'RSTAR4D'
OPTIONS = dict(S=10,T=3,num_M=4,num_rot=8,num_Q=32,sizeP=9,inP=5,
               padding=4,ifini=1,etaM=1,etaX=5)
SCALE = 2550.0  # 0.1 mm^-1 maps to 255. Do not clip the original CT.


def make_osc():
    model=OSCNet(SimpleNamespace(**OPTIONS))
    # Several upstream Parameters are views created by expand(). Materialize
    # overlapping storage once, otherwise Adam and load_state_dict fail.
    for param in model.parameters():
        if not param.is_contiguous():
            param.data=param.data.clone(memory_format=torch.contiguous_format)
    return model


def load_osc(weights,device):
    obj=torch.load(weights,map_location='cpu',weights_only=True)
    if obj['options']!=OPTIONS or obj['scale']!=SCALE:
        raise ValueError('Incompatible OSCNet architecture or intensity convention')
    m=make_osc()
    m.load_state_dict(obj['state_dict'],strict=True)
    return m.to(device).eval()


def prior_forward(osc,mu):
    """mu is a N1HW batch in physical units. No metal trace or MAR interpolation."""
    p=mu*SCALE
    return osc(p,p,torch.ones_like(p))


def clean_prior(osc,mu):
    # Mirror the same context used by the precomputation path.
    ext=torch.nn.functional.pad(mu,(16,)*4,mode='reflect')
    _,xs,_=prior_forward(osc,ext)
    return xs[-1][:,:,16:-16,16:-16]/SCALE


class RSTARWithOSC(nn.Module):
    """Differentiable normalized [B,2,T,Z,H,W] interface for local training."""
    def __init__(self,rstar,osc,normalization):
        super().__init__()
        self.rstar=rstar
        self.osc=osc
        self.stage=rstar.stage
        self.scale=float(normalization['scale'])
        self.offset=float(normalization['offset'])
        if self.scale<=0:
            raise ValueError("Positive normalization scale required")

    def forward(self,x):
        if x.ndim!=6 or x.shape[1]!=2:
            raise ValueError("Expected [B,2,T,Z,Y,X]")
        b,_,t,z,h,w=x.shape
        p=x[:,1,0].reshape(b*z,1,h,w)*self.scale-self.offset
        clean=clean_prior(self.osc,p).reshape(b,1,1,z,h,w)
        updated=((clean+self.offset)/self.scale).expand(-1,1,t,-1,-1,-1)
        return self.rstar(torch.cat((x[:,:1],updated),dim=1).contiguous())


@torch.no_grad()
def preprocess(osc,p,batch=4,return_x=False):
    """Run full axial planes before any RSTAR tiling. Discard padding only."""
    if p.ndim!=3 or not np.isfinite(p).all() or batch<1:
        raise ValueError('Expected finite prior ZYX and positive batch')
    device=next(osc.parameters()).device
    osc.eval()
    out=np.empty_like(p,dtype='f4')
    xout=np.empty_like(out)
    for j in range(0,len(p),batch):
        sl=slice(j,j+batch)
        mu=torch.tensor(p[sl],device=device,dtype=torch.float32)[:,None]
        ext=torch.nn.functional.pad(mu,(16,)*4,mode='reflect')
        _,xs,art=prior_forward(osc,ext)
        out[sl]=(mu[:,0]-art[-1][:,0,16:-16,16:-16]/SCALE).cpu().numpy()
        xout[sl]=(xs[-1][:,0,16:-16,16:-16]/SCALE).cpu().numpy()
    if not np.isfinite(out).all() or not np.isfinite(xout).all():
        raise FloatingPointError('Invalid OSC residual')
    return (out,xout) if return_x else xout


def rstar_api(source=DEFAULT_RSTAR):
    source=Path(source).resolve()
    if not (source/'rstar4d/models/model.py').is_file():
        raise FileNotFoundError(f'RSTAR4D source missing under {source}')
    sys.path.insert(0,str(source))
    from rstar4d.models import create_model
    from rstar4d.inference.sliding_window import predict_volume
    return create_model,predict_volume
