"""Joint fine/coarse image-domain objective with a frozen coarse correction."""
from __future__ import annotations
import numpy as np
import torch
from .observed_coarse import CoarseBank,CoarseObservedRefiner,COARSE_SCHEMA,sample_coarse_correction
from .phase_data_v2 import crop_regions,gpu_sample


def _check(parent,pred,coarse,fine_scale,coarse_scale):
    if parent.shape!=pred.shape or parent.shape!=coarse.shape or not 0<fine_scale<=2 or not 0<=coarse_scale<=2:raise ValueError('Invalid guided composition')

def compose_guided_prediction(parent,pred,coarse,fine_scale,coarse_scale):
    _check(parent,pred,coarse,fine_scale,coarse_scale)
    return parent+fine_scale*(pred-parent)+coarse_scale*coarse

def guided_shared_target(target,parent,coarse,valid,fine_scale,coarse_scale):
    _check(parent,target,coarse,fine_scale,coarse_scale)
    if valid.shape!=target.shape:raise ValueError('Invalid fixed labelled support')
    w=valid.float();error=(target-parent-coarse_scale*coarse)/fine_scale
    return (error*w).sum(0)/w.sum(0).clamp_min(1)

@torch.no_grad()
def build_guidance(checkpoint,coarse_dir,scans,origins,p,split,target_batch=2):
    """Compute frozen normalized coarse predictions only from observed images."""
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True);op=saved['protocol']
    if op.get('schema')!=COARSE_SCHEMA or op.get('smoke') or op['train_ids']!=split['train'] or op['val_ids']!=split['val'] or op['parent_sha256']!=p['checkpoint_sha256'] or op['calibration_sha256']!=p['calibration_sha256']:raise ValueError('Ineligible frozen coarse guidance')
    model=CoarseObservedRefiner(**op['model_options']).cuda().eval();model.load_state_dict(saved['model']);model.requires_grad_(False);del saved
    out={}
    for s in scans:
        b=CoarseBank(coarse_dir/f'{s.cid}.h5',p)
        if b.meta['case']!=s.cid or b.meta['split']!=s.split:raise ValueError('Coarse guidance split mismatch')
        d=gpu_sample(b.load());parts=[]
        for j in range(0,len(s.phases),target_batch):
            ids=list(range(j,min(j+target_batch,len(s.phases))))
            with torch.autocast('cuda',dtype=torch.float16):pred=model(d['parent'],d['sparse'],d['static'],ids,d['coords'])
            parts.append((pred-d['parent'][ids]).float())
        delta=torch.cat(parts);out[s.cid]={}
        for o in origins[s.cid]:
            region,_=crop_regions(o,s.shape);start=tuple(x.start for x in region);shape=tuple(x.stop-x.start for x in region)
            x=sample_coarse_correction(delta,start,shape)
            if not torch.isfinite(x).all():raise FloatingPointError('Nonfinite coarse guidance')
            out[s.cid][tuple(o)]=x.half().cpu().numpy()
        print('GUIDANCE',s.cid,len(out[s.cid]),flush=True);del d,delta,parts
    return out
