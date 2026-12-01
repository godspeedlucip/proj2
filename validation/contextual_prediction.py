"""Wider observable input context with unchanged output tile/overlap blending.

A 16x128x128 output tile can be inferred from an aligned 16x192x192
input window and cropped back. This isolates the model's spatial context
limitation without changing output coverage, Gaussian weights or metrics.
It is explicitly a different inference algorithm, not the original baseline.
"""
from itertools import product
import contextlib,math
import numpy as np
import torch
from rstar4d.models import forward_volume
from rstar4d.inference.sliding_window import starts,gaussian_weight
from validation.context_window_diagnostic import enlarged_window
from validation.spatial_tta import ensemble_prediction


def predict_volume_context(model,cbct,prior,normalization,tile=(16,128,128),overlap=(8,64,64),context=(16,192,192),device='cpu',amp=True,tta='identity'):
    if cbct.ndim!=4 or prior.shape!=cbct.shape[1:] or getattr(model,'stage',2)!=2 or tta not in ('identity','flips4','dihedral8'):raise ValueError('Invalid Stage II context prediction input')
    shape=cbct.shape[1:];tile=tuple(tile);context=tuple(context);alignment=(2,8,8);device=torch.device(device);scale=normalization['scale'];offset=normalization['offset'];model.eval()
    if any(c<k or c%a for k,c,a in zip(tile,context,alignment)):raise ValueError('Input context must cover and align with output tile')
    positions=[starts(n,k,o,a) for n,k,o,a in zip(shape,tile,overlap,alignment)];padded=tuple(max(c,math.ceil(n/a)*a) for n,c,a in zip(shape,context,alignment))
    result=np.zeros(cbct.shape,np.float32);denominator=np.zeros(shape,np.float32);weight=gaussian_weight(tile)
    for origin in product(*positions):
        output_slices=tuple(slice(o,min(o+k,n)) for o,k,n in zip(origin,tile,shape));real=tuple(s.stop-s.start for s in output_slices)
        start,crop=enlarged_window(padded,origin,tile,context,alignment);sl=tuple(slice(o,min(o+k,n)) for o,k,n in zip(start,context,shape))
        c=np.asarray(cbct[(slice(None),)+sl],dtype=np.float32);p=np.asarray(prior[sl],dtype=np.float32);pads=[(0,k-(s.stop-s.start)) for k,s in zip(context,sl)]
        c=np.pad(c,[(0,0)]+pads,mode='edge');p=np.pad(p,pads,mode='edge');x=np.stack(((c+offset)/scale,np.broadcast_to((p+offset)/scale,c.shape)))
        tensor=torch.from_numpy(np.ascontiguousarray(x)).unsqueeze(0).to(device);ac=torch.cuda.amp.autocast() if device.type=='cuda' and amp else contextlib.nullcontext()
        with torch.no_grad(),ac:pred=forward_volume(model,tensor) if tta=='identity' else ensemble_prediction(lambda v:forward_volume(model,v),tensor)[tta]
        if not torch.isfinite(pred).all():raise FloatingPointError('Nonfinite context prediction')
        output=pred[(0,0,slice(None))+crop].float().cpu().numpy();clipped=tuple(slice(0,n) for n in real);w=weight[clipped]
        result[(slice(None),)+output_slices]+=output[(slice(None),)+clipped]*w;denominator[output_slices]+=w
    if not np.all(denominator>0):raise RuntimeError('Uncovered context prediction voxels')
    np.divide(result,denominator[None],out=result);result*=scale;result-=offset;return result
