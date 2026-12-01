"""Apply a trained phase-shared global prior correction to physical predictions.

Only host output, phase FDK and static prior are inputs to correction_field;
GT and validity masks are intentionally absent. The blockwise reconstruction
matches the exact training/validation error moments. The same correction can
be applied to the host or to a separately selected local PIDA prediction,
provided that the latter composition is evaluated on validation first.
"""
import numpy as np
from validation.collect_axial_profiles import observable_profiles
from validation.coarse_profiles import coarse_observable_features
from validation.axial_calibration import predict_calibration
from validation.coarse_calibration import predict_coarse
from validation.hybrid_calibration import block_reduce_features,predict_hybrid


def correction_field(saved,host,cbct,prior,device='cpu'):
    if host.ndim!=4 or cbct.shape!=host.shape or prior.shape!=host.shape[1:]:raise ValueError('Invalid host/reference geometry')
    scale=float(saved['normalization_scale']);kind=saved['kind']
    if not np.isfinite(scale) or scale<=0:raise ValueError('Invalid intensity scale')
    if kind=='axial_prior_calibration':
        names,x=observable_profiles(host,cbct,prior,scale,4);geometry=None
        if names!=saved['feature_names']:raise ValueError('Axial feature schema mismatch')
        delta=predict_calibration(saved['model'],x)
    elif kind=='hybrid_prior_calibration':
        geometry=tuple(saved['block_zyx']);anames,ax=observable_profiles(host,cbct,prior,scale,4);names,x=coarse_observable_features(host,cbct,prior,scale,geometry)
        if names!=saved['feature_names'] or anames!=saved['axial_feature_names']:raise ValueError('Hybrid feature schema mismatch')
        delta=predict_hybrid(saved['model'],block_reduce_features(ax,geometry[0]),x)
    elif kind=='coarse_prior_calibration':
        geometry=tuple(saved['block_zyx']);names,x=coarse_observable_features(host,cbct,prior,scale,geometry)
        if names!=saved['feature_names']:raise ValueError('Coarse feature schema mismatch')
        delta=predict_coarse(saved['model'],x,device)
    else:raise ValueError('Unknown calibration artifact kind')
    if not np.isfinite(delta).all():raise FloatingPointError('Nonfinite predicted correction')
    return delta,geometry


def apply_correction(prediction,delta,block,scale,inplace=False):
    """Add the exact physical correction, one Z slab at a time."""
    if prediction.ndim!=4 or not np.issubdtype(prediction.dtype,np.floating) or not np.isfinite(scale) or scale<=0:raise ValueError('Invalid physical prediction')
    t,z,y,x=prediction.shape;d=np.asarray(delta)
    if not np.isfinite(d).all():raise FloatingPointError('Nonfinite correction')
    out=prediction if inplace else prediction.copy()
    if block is None:
        if d.shape!=(z,):raise ValueError('Axial correction shape mismatch')
        for lo in range(0,z,16):
            hi=min(z,lo+16);out[:,lo:hi]+=(scale*d[lo:hi]).astype(out.dtype)[None,:,None,None]
    else:
        block=tuple(map(int,block))
        if len(block)!=3 or min(block)<1 or d.shape!=tuple((n+k-1)//k for n,k in zip((z,y,x),block)):raise ValueError('Coarse correction shape mismatch')
        bz,by,bx=block
        for i in range(len(d)):
            plane=np.repeat(np.repeat(d[i],by,axis=0),bx,axis=1)[:y,:x];out[:,i*bz:min(z,(i+1)*bz)]+=(scale*plane).astype(out.dtype)[None,None]
    return out
