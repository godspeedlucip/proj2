"""Joint fine/coarse image-domain objective with a frozen coarse correction."""
from __future__ import annotations
import numpy as np
import torch
from .observed_coarse import CoarseBank,CoarseObservedRefiner,COARSE_SCHEMA,sample_coarse_correction
from .observed_aniso import AnisoBank,ANISO_SCHEMA,ANISO_FACTOR,predict_aniso_grid,sample_aniso_correction
from .observed_encoding import HALF_ENCODING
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
def build_guidance(checkpoint,coarse_dir,scans,origins,p,split,target_batch=2,*,aniso_checkpoint=None,aniso_dir=None,old_scale=1.,aniso_scale=0.):
    """Compute frozen normalized coarse predictions only from observed images."""
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True);op=saved['protocol']
    if op.get('schema')!=COARSE_SCHEMA or op.get('smoke') or op['train_ids']!=split['train'] or op['val_ids']!=split['val'] or op['parent_sha256']!=p['checkpoint_sha256'] or op['calibration_sha256']!=p['calibration_sha256']:raise ValueError('Ineligible frozen coarse guidance')
    model=CoarseObservedRefiner(**op['model_options']).cuda().eval();model.load_state_dict(saved['model']);model.requires_grad_(False);del saved
    aniso=None;ap=None
    if bool(aniso_checkpoint)!=bool(aniso_dir) or not 0<=old_scale<=2 or not 0<=aniso_scale<=2 or (not aniso_checkpoint and aniso_scale!=0):raise ValueError('Invalid mixed coarse guidance')
    if aniso_checkpoint:
        saved=torch.load(aniso_checkpoint,map_location='cpu',weights_only=True);ap=saved['protocol']
        if ap.get('schema')!=ANISO_SCHEMA or ap['factor']!=list(ANISO_FACTOR) or ap['smoke'] or ap['train_ids']!=split['train'] or ap['val_ids']!=split['val'] or ap['parent_sha256']!=p['checkpoint_sha256'] or ap['calibration_sha256']!=p['calibration_sha256']:raise ValueError('Ineligible frozen anisotropic guidance')
        aniso=CoarseObservedRefiner(**ap['model_options']).cuda().eval();aniso.load_state_dict(saved['model']);aniso.requires_grad_(False);del saved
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
        adelta=None
        if aniso is not None:
            ab=AnisoBank(aniso_dir/f'{s.cid}.h5',p)
            if ab.meta['case']!=s.cid or ab.meta['split']!=s.split or ab.meta.get('encoding')!=HALF_ENCODING:raise ValueError('Anisotropic guidance split or half encoding mismatch')
            av=ab.load();q=gpu_sample({k:av[k] for k in ('parent','sparse','static','coords')});adelta=predict_aniso_grid(aniso,q,target_batch=ap['targets'],core_z=ap['core_z'],halo_z=ap['halo_z']);del av,q
        for o in origins[s.cid]:
            region,_=crop_regions(o,s.shape);start=tuple(x.start for x in region);shape=tuple(x.stop-x.start for x in region)
            x=sample_coarse_correction(delta,start,shape)*old_scale
            if adelta is not None:x+=aniso_scale*sample_aniso_correction(adelta,start,shape)
            if not torch.isfinite(x).all():raise FloatingPointError('Nonfinite coarse guidance')
            out[s.cid][tuple(o)]=x.half().cpu().numpy()
        print('GUIDANCE',s.cid,len(out[s.cid]),flush=True);del d,delta,parts,adelta
    return out
