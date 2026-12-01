"""Inference-only parameter averages of compatible, full-train observed models."""
from __future__ import annotations
import copy,math
import torch
from .observed_data import SCHEMA

def average_observed_checkpoints(checkpoints,source_hashes,weights,train_ids,val_ids,parent_hash,calibration_hash):
    if len(checkpoints)<2 or len(checkpoints)!=len(weights) or len(checkpoints)!=len(source_hashes) or len(set(source_hashes))!=len(source_hashes) or any(not math.isfinite(w) or w<=0 for w in weights):
        raise ValueError('Need distinct checkpoints with positive finite weights')
    weights=[float(w/sum(weights)) for w in weights]
    pp=[c['protocol'] for c in checkpoints];reference=pp[0]
    contract=['parent','sparse','static','spacing','targets','coords']
    for c,p in zip(checkpoints,pp):
        if c.get('stage')!='joint' or p.get('schema')!=SCHEMA or p.get('input_contract')!=contract or p.get('smoke') is not False or p.get('train_ids')!=train_ids or p.get('val_ids')!=val_ids or p.get('parent_sha256')!=parent_hash or p.get('calibration_sha256')!=calibration_hash or not p.get('refine') or p.get('model_options')!=reference['model_options'] or p.get('motion')!=reference['motion']:
            raise ValueError('Incompatible or non-formal observed checkpoint')
    guides=[p['coarse_guidance'] for p in pp if 'coarse_guidance' in p]
    if len({g.get('checkpoint_sha256') for g in guides})>1 or len({g['aniso_checkpoint_sha256'] for g in guides if 'aniso_checkpoint_sha256' in g})>1:
        raise ValueError('Conflicting frozen guidance checkpoints')
    states=[c['model'] for c in checkpoints]
    if any(set(s)!=set(states[0]) for s in states):raise ValueError('Different model keys')
    mean={}
    for k,t in states[0].items():
        ts=[s[k] for s in states]
        if not t.is_floating_point() or any(v.shape!=t.shape or v.dtype!=t.dtype or v.device.type!='cpu' or not torch.isfinite(v).all() for v in ts):raise ValueError('Incompatible model tensor: '+k)
        z=torch.zeros_like(t,dtype=torch.float64)
        for v,w in zip(ts,weights):z.add_(v.double(),alpha=w)
        mean[k]=z.to(t.dtype)
    keys=('schema','input_contract','train_ids','val_ids','smoke','parent_sha256','calibration_sha256','model_options','motion','refine')
    protocol={k:copy.deepcopy(reference[k]) for k in keys}
    if guides:protocol['coarse_guidance']=copy.deepcopy(max(guides,key=lambda x:'aniso_checkpoint_sha256' in x))
    protocol['weight_average']={'source_sha256':list(source_hashes),'weights':weights}
    return {'stage':'joint','epoch':max(c['epoch'] for c in checkpoints),'model':mean,'protocol':protocol,'selected_weights':'inference_only_parameter_average'}
