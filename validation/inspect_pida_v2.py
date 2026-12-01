"""Evaluate v2's attention and direct contribution on locked validation crops.

Never uses test scans. DA-off is a post-training diagnostic, not a substitute
for a matched retraining control. Source model/weights are not modified.
"""
import argparse
from collections import defaultdict
from pathlib import Path
import math

import torch
import numpy as np

from rstar4d.data.contracts import validate_manifest, snapshot
from rstar4d.data.sampling import PatchDataset
from rstar4d.models import model_from_checkpoint, forward_volume
from rstar4d.models import pida_v2
from rstar4d.training.checkpoint import load_checkpoint
from rstar4d.utils.io import atomic_json, sha256


def inspect(checkpoint, output, per_case):
    torch.set_num_threads(4)
    if not torch.cuda.is_available(): raise RuntimeError('GPU access required')
    ck=load_checkpoint(checkpoint)
    if ck['pida_da']['version']!=2: raise ValueError('Expected PIDA v2')
    manifest=Path(ck['manifest']); split=ck['split']; cfg=ck['config']
    records=validate_manifest(manifest,split,verified=manifest.with_name('verified_pairs.json'))
    if ck['data_snapshot']!=snapshot(records,split): raise ValueError('Dataset changed')
    val=[row for row in records if row['case_id'] in split['val']]
    samples=[]; counts=defaultdict(int)
    for spec in ck['validation_samples']:
        case=spec['case_id']
        if case not in split['val']: raise ValueError('Checkpoint validation crop is not a val scan')
        if counts[case]<per_case: samples.append(spec); counts[case]+=1
    data=PatchDataset(val,cfg,2,0,len(samples),samples)
    model=model_from_checkpoint(ck).cuda().eval()
    parent=model_from_checkpoint(load_checkpoint(ck['initialization']['path'],False)).cuda().eval()
    observed=defaultdict(list); rms=defaultdict(list)
    original_match=pida_v2.calibrated_match
    original_forward=model.pida_da.forward_scale
    def match(query,key,**kwargs):
        indices,strength=original_match(query,key,**kwargs)
        h,w=query.shape[-2:]; positions=torch.arange(h*w,device=indices.device)[None,:]
        displacement=((indices//w-positions//w).square()+(indices%w-positions%w).square()).float().sqrt()
        name={0:'4',4:'2',3:'1'}[kwargs['radius']]
        observed[name].append((strength.detach().cpu().numpy().ravel(),displacement.detach().cpu().numpy().ravel()))
        return indices,strength
    def forward(source,features,scale):
        out=original_forward(source,features,scale)
        rms[str(scale)].append(float(out.float().square().mean().sqrt()/features.float().square().mean().sqrt().clamp_min(1e-8)))
        return out
    def no_da(source,features,scale):
        b,_,t,z,h,w=features.shape
        return features.new_zeros(b,model.pida_da.scales[str(scale)].out_channels,t,z,h,w)
    results=[]
    try:
        pida_v2.calibrated_match=match
        for i in range(len(data)):
            item=data[i]; x=item['input'][None].cuda(); gt=item['target'][None].cuda(); valid=item['valid'][None].cuda()
            with torch.inference_mode(), torch.autocast('cuda',enabled=cfg['amp']):
                model.pida_da.forward_scale=forward
                pred=forward_volume(model,x).float()
                model.pida_da.forward_scale=no_da
                off=forward_volume(model,x).float()
                reference=forward_volume(parent,x).float()
            peak=(cfg['loss']['window'][1]-cfg['loss']['window'][0])/cfg['normalization']['scale']
            def psnr(p): return 10*math.log10(peak**2/max(float((p-gt)[valid].square().mean()),1e-20))
            row={'case_id':item['case_id'],'origin':item['origin'].tolist(),'psnr_v2':psnr(pred),
                 'psnr_da_off':psnr(off),'psnr_parent':psnr(reference)}
            row['da_delta_db']=row['psnr_v2']-row['psnr_da_off']; row['parent_delta_db']=row['psnr_v2']-row['psnr_parent']
            results.append(row); print(row,flush=True)
    finally:
        pida_v2.calibrated_match=original_match; model.pida_da.forward_scale=original_forward
    scales={}
    for scale,samples in observed.items():
        strengths=np.concatenate([x[0] for x in samples]); distances=np.concatenate([x[1] for x in samples])
        scales[scale]={'strength_quantiles_10_50_90':np.quantile(strengths,[.1,.5,.9]).tolist(),
          'strength_mean':float(strengths.mean()),'feature_displacement_median':float(np.median(distances)),
          'da_to_decoder_rms_ratios':rms[scale]}
    by_case=defaultdict(list)
    for row in results: by_case[row['case_id']].append(row)
    aggregate={key:float(np.mean([np.mean([r[key] for r in rows]) for rows in by_case.values()])) for key in ('psnr_v2','psnr_da_off','psnr_parent','da_delta_db','parent_delta_db')}
    atomic_json(output,{'checkpoint_sha256':sha256(checkpoint),'epoch':ck['completed_epoch'],
                       'scope':'validation crops only; DA-off inference diagnostic', 'by_scale':scales,
                       'crops':results,'scan_equal_crop_means':aggregate})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True); parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--per-case',type=int,default=1)
    args=parser.parse_args()
    if args.per_case<1: parser.error('--per-case must be positive')
    args.out.parent.mkdir(parents=True,exist_ok=True)
    inspect(args.checkpoint,args.out,args.per_case)
