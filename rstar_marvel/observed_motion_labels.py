"""Optional training targets derived from existing train GT images only.

These pseudo-fields never enter model.forward, and are not PAR, projections,
validation fields or ground-truth source-phase contributions.
"""
import json
from pathlib import Path
import h5py
import numpy as np
import torch
from torch.nn import functional as F
from .observed_data import SCHEMA

MOTION_LABEL_SCHEMA='observed_gt_image_registration_targets_v1_no_par'

class MotionLabelBank:
    def __init__(self,path,scan,provenance):
        self.path=Path(path)
        with h5py.File(path,'r') as f:
            m=json.loads(f.attrs['recipe']);self.meta=m
            if set(f)!={'origins','targets','control'} or m['schema']!=MOTION_LABEL_SCHEMA or m['source_schema']!=SCHEMA or m['split']!='train' or scan.split!='train' or m['case']!=scan.cid or m['parent_sha256']!=provenance['checkpoint_sha256'] or m['calibration_sha256']!=provenance['calibration_sha256'] or m['phases']!=list(scan.phases):raise ValueError('Invalid train-only motion label bank')
            self.origins=tuple(tuple(x) for x in f['origins'][:]);self.targets=f['targets'][:];self.controls=f['control'][:]
        if len(set(self.origins))!=len(self.origins) or not set(self.origins)<=set(scan.origins) or self.targets.ndim!=2 or self.controls.ndim!=7 or self.controls.shape[:4]!=(len(self.origins),self.targets.shape[1],len(scan.phases),3) or self.targets.shape[0]!=len(self.origins) or not np.isfinite(self.controls).all() or (self.targets<0).any() or (self.targets>=len(scan.phases)).any():raise ValueError('Invalid motion label fields')
        if any(len(set(row))!=len(row) for row in self.targets):raise ValueError('Duplicate labelled phase')
        self.lookup={o:i for i,o in enumerate(self.origins)}
    def target_ids(self,origin):return tuple(int(x) for x in self.targets[self.lookup[tuple(origin)]])
    def fields(self,origin,ids,shape,device,flips=(False,False)):
        j=self.lookup[tuple(origin)];target_index=[list(self.targets[j]).index(v) for v in ids]
        raw=torch.as_tensor(self.controls[j,target_index],device=device,dtype=torch.float32)
        return expand_motion_labels(raw,shape,self.meta['max_mm'],flips)

def expand_motion_labels(raw,shape,max_mm,flips=(False,False)):
    if raw.ndim!=6 or raw.shape[2]!=3 or max_mm<=0 or len(flips)!=2:raise ValueError('Bad label control grid')
    x=max_mm*torch.tanh(F.interpolate(raw.flatten(0,1).float(),size=tuple(shape),mode='trilinear',align_corners=False)).reshape(*raw.shape[:3],*shape)
    for idx,flip in enumerate(flips):
        if flip:
            x=x.flip(idx-2);x[:,:,idx+1]*=-1
    return x
