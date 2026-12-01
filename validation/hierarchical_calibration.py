"""Learn separate large-scale and detailed spatial residuals from exact moments.

Pooling uses only observable per-block features, with unweighted partial edge
blocks. GT moments are pooled separately for exact coarse-level supervision.
Both learned residual fields are expanded to the original correction grid.
"""
import numpy as np
from validation.coarse_calibration import CoarseProfile,expand_block_delta
from validation.cross_scale_calibration import fit_cross_scale,predict_cross_scale


def _factor(factor):
    value=tuple(map(int,factor))
    if len(value)!=3 or min(value)<1:raise ValueError('Invalid multiscale pooling factor')
    return value


def _sum(x,factor):
    a=np.asarray(x,dtype=np.float64)
    for axis,k in enumerate(factor):a=np.add.reduceat(a,np.arange(0,a.shape[axis],k),axis=axis)
    return a


def pool_features(features,factor):
    factor=_factor(factor);x=np.asarray(features)
    if x.ndim!=4:raise ValueError('Expected Z,Y,X,F observable feature grid')
    counts=_sum(np.ones(x.shape[:3],dtype=np.float64),factor)
    return (_sum(x,factor)/counts[...,None]).astype(np.float32)


def coarsen_profile(p,factor):
    factor=_factor(factor);n=_sum(p.counts,factor);s=_sum(p.sse,factor);b=_sum(p.counts*p.bias,factor)/np.maximum(n,1)
    return CoarseProfile(p.case_id,p.group,pool_features(p.features,factor),n,b,s)


def fit_coarse_to_fine(profiles,axis,names,axial_names,factor=(2,2,2),coarse_epochs=160,epochs=240,width=24,seed=2026,device='cpu'):
    from validation.hybrid_calibration import block_axial_profile,after_correction
    factor=_factor(factor);coarse=[coarsen_profile(p,factor) for p in profiles];coarse_axis=[block_axial_profile(p,factor[0]) for p in axis];by={p.case_id:p for p in coarse_axis};coarse_by={p.case_id:p for p in coarse}
    first=fit_cross_scale(coarse,coarse_axis,names,axial_names,epochs=coarse_epochs,width=width,seed=seed,device=device)
    residual=[]
    for p in profiles:
        d=predict_cross_scale(first,by[p.case_id].features,coarse_by[p.case_id].features,device);residual.append(after_correction(p,expand_block_delta(d,factor,p.bias.shape)))
    second=fit_cross_scale(residual,axis,names,axial_names,epochs=epochs,width=width,seed=seed+1,device=device)
    return {'method':'coarse_to_fine','factor':list(factor),'coarse':first,'fine':second,'coarse_epochs':coarse_epochs,'epochs':epochs}


def predict_coarse_to_fine(model,axial_features,coarse_features,device='cpu'):
    from validation.hybrid_calibration import block_reduce_features
    factor=_factor(model['factor']);x=pool_features(coarse_features,factor);a=block_reduce_features(axial_features,factor[0]);d=predict_cross_scale(model['coarse'],a,x,device)
    return expand_block_delta(d,factor,coarse_features.shape[:3])+predict_cross_scale(model['fine'],axial_features,coarse_features,device)
