"""Frozen, observable-only global prior residual for RSTAR inference."""
from pathlib import Path
import numpy as np
import torch
from rstar4d.utils.io import sha256


def load_global_calibration(path,host_sha,normalization,mode,tile,overlap):
    path=Path(path);saved=torch.load(path,map_location='cpu',weights_only=True)
    if saved.get('host_sha256')!=host_sha:raise ValueError('Global calibration host checkpoint mismatch')
    if saved.get('kind') not in ('axial_prior_calibration','hybrid_prior_calibration','coarse_prior_calibration'):raise ValueError('Unknown global calibration kind')
    if float(saved.get('normalization_scale',0))!=float(normalization['scale']) or float(normalization.get('offset',0))!=0:raise ValueError('Global calibration normalization differs')
    # The trained observable feature distributions use this exact output tiling.
    if mode!='tiled' or tuple(tile)!=(16,128,128) or tuple(overlap)!=(8,64,64):raise ValueError('Global calibration requires trained tile ZYX 16,128,128 and overlap 8,64,64')
    return saved,{'kind':saved['kind'],'sha256':sha256(path),'host_sha256':host_sha,'phase_shared':True}


def apply_global_calibration(saved,prediction,cbct,prior):
    # These three arrays are the only image inputs. No target or mask is needed.
    from validation.calibrated_prediction import correction_field,apply_correction
    d,block=correction_field(saved,prediction,np.asarray(cbct),np.asarray(prior),device='cpu')
    return apply_correction(prediction,d,block,float(saved['normalization_scale']),inplace=True)
