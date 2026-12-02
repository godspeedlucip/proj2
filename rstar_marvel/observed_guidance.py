"""Joint fine/coarse image-domain objective with a frozen coarse correction."""
from __future__ import annotations
import math
import numpy as np
import torch
from .observed_coarse import CoarseBank,CoarseObservedRefiner,CoarseResidualEnsemble,COARSE_SCHEMA,sample_coarse_correction
from .observed_aniso import AnisoBank,ANISO_SCHEMA,ANISO_FACTOR,predict_aniso_grid,sample_aniso_correction
from .observed_encoding import HALF_ENCODING
from .phase_data_v2 import crop_regions,gpu_sample
from .observed_data import SCHEMA
from .observed_refiner import ObservedMotionRefiner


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
def frozen_fine_guidance(models,motions,scales,parent,sparse,static,spacing,coords,*,target_batch=5):
    if not len(models)==len(motions)==len(scales) or not models or any(not math.isfinite(v) or not 0<v<=2 for v in scales) or sum(scales)>2 or target_batch<1:raise ValueError('Invalid frozen fine guides')
    if parent.ndim!=4 or sparse.shape!=parent.shape or static.shape!=parent.shape[1:] or coords.shape!=(3,*static.shape):raise ValueError('Invalid fine guide observations')
    out=torch.zeros_like(parent,dtype=torch.float32)
    for j in range(0,len(parent),target_batch):
        ids=list(range(j,min(j+target_batch,len(parent))))
        for model,motion,weight in zip(models,motions,scales):
            with torch.autocast(parent.device.type,dtype=torch.float16,enabled=parent.device.type=='cuda'):
                pred,_=model(parent,sparse,static,spacing,ids,coords,motion=motion)
            out[ids]+=(pred-parent[ids]).float()*weight
    if not torch.isfinite(out).all():raise FloatingPointError('Nonfinite fine guidance')
    return out

def check_fine_guidance_sources(guided,fine_hashes,fine_weights,aniso_hashes,aniso_weights):
    if len(fine_hashes)!=len(fine_weights) or len(aniso_hashes)!=len(aniso_weights):raise ValueError('Guidance lock shape mismatch')
    fine={h for h,w in zip(fine_hashes,fine_weights) if w>0};aniso={h for h,w in zip(aniso_hashes,aniso_weights) if w>0}
    for g in guided:
        if not set(g.get('fine_reference_sha256',[]))<=fine or not set(g.get('aniso_reference_sha256',[]))<=aniso:
            raise ValueError('Frozen guide must be a nonzero locked ensemble component')

@torch.no_grad()
def build_guidance(checkpoint,coarse_dir,scans,origins,p,split,target_batch=2,*,aniso_checkpoint=None,aniso_dir=None,old_scale=1.,aniso_scale=0.,aniso_reference_checkpoints=(),aniso_reference_weights=(),fine_checkpoints=(),fine_scales=(),fine_target_batch=5):
    """Compute frozen normalized coarse predictions only from observed images."""
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True);op=saved['protocol']
    if op.get('schema')!=COARSE_SCHEMA or op.get('smoke') or op['train_ids']!=split['train'] or op['val_ids']!=split['val'] or op['parent_sha256']!=p['checkpoint_sha256'] or op['calibration_sha256']!=p['calibration_sha256']:raise ValueError('Ineligible frozen coarse guidance')
    model=CoarseObservedRefiner(**op['model_options']).cuda().eval();model.load_state_dict(saved['model']);model.requires_grad_(False);del saved
    aniso=None;ap=None
    if bool(aniso_checkpoint)!=bool(aniso_dir) or not 0<=old_scale<=2 or not 0<=aniso_scale<=2 or (not aniso_checkpoint and aniso_scale!=0):raise ValueError('Invalid mixed coarse guidance')
    if aniso_reference_checkpoints and not aniso_checkpoint:raise ValueError('Anisotropic references need primary')
    if bool(aniso_reference_checkpoints)!=bool(aniso_reference_weights):raise ValueError('Anisotropic reference weights mismatch')
    if aniso_checkpoint:
        amodels=[];context=None
        for path in (aniso_checkpoint,*aniso_reference_checkpoints):
            saved=torch.load(path,map_location='cpu',weights_only=True);q=saved['protocol']
            if q.get('schema')!=ANISO_SCHEMA or q['factor']!=list(ANISO_FACTOR) or q['smoke'] or q['train_ids']!=split['train'] or q['val_ids']!=split['val'] or q['parent_sha256']!=p['checkpoint_sha256'] or q['calibration_sha256']!=p['calibration_sha256']:raise ValueError('Ineligible frozen anisotropic guidance')
            c=(q['targets'],q['core_z'],q['halo_z'])
            if context is not None and c!=context:raise ValueError('Aniso guidance context mismatch')
            context=c;ap=q
            m=CoarseObservedRefiner(**q['model_options']).cuda().eval();m.load_state_dict(saved['model']);m.requires_grad_(False);amodels.append(m);del saved
        aniso=amodels[0] if len(amodels)==1 else CoarseResidualEnsemble(amodels,aniso_reference_weights).cuda().eval()
    if len(fine_checkpoints)!=len(fine_scales) or len(set(fine_checkpoints))!=len(fine_checkpoints) or any(not math.isfinite(v) or not 0<v<=2 for v in fine_scales) or sum(fine_scales)>2 or fine_target_batch<1:raise ValueError('Invalid frozen fine reference configuration')
    fmodels=[];fmotion=[]
    for path in fine_checkpoints:
        saved=torch.load(path,map_location='cpu',weights_only=True);q=saved['protocol']
        if q.get('schema')!=SCHEMA or q.get('input_contract')!=['parent','sparse','static','spacing','targets','coords'] or q['smoke'] or saved.get('stage')!='joint' or not q['refine'] or q['train_ids']!=split['train'] or q['val_ids']!=split['val'] or q['parent_sha256']!=p['checkpoint_sha256'] or q['calibration_sha256']!=p['calibration_sha256']:raise ValueError('Ineligible frozen fine reference')
        m=ObservedMotionRefiner(**q['model_options']).cuda().eval();m.load_state_dict(saved['model']);m.requires_grad_(False);fmodels.append(m);fmotion.append(q['motion']);del saved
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
            if fmodels:
                sample=gpu_sample(s.resident(o))
                x+=frozen_fine_guidance(fmodels,fmotion,fine_scales,sample['parent'],sample['sparse'],sample['static'],sample['spacing'],sample['coords'],target_batch=fine_target_batch)
                del sample
            if not torch.isfinite(x).all():raise FloatingPointError('Nonfinite coarse guidance')
            out[s.cid][tuple(o)]=x.half().cpu().numpy()
        print('GUIDANCE',s.cid,len(out[s.cid]),flush=True);del d,delta,parts,adelta
    return out
