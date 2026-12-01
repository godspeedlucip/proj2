"""Validation-only component diagnostic of native-resolution PIDA v4 transfer."""
import argparse
from collections import defaultdict
from pathlib import Path
import math
import numpy as np
import torch
from rstar4d.data.contracts import validate_manifest,snapshot
from rstar4d.data.sampling import PatchDataset
from rstar4d.models import model_from_checkpoint,forward_volume,pida_flow_v4
from rstar4d.training.checkpoint import load_checkpoint
from rstar4d.training.prior_supervision import oracle_targets
from rstar4d.utils.io import atomic_json,sha256


def inspect(checkpoint,out,per_case):
    if not torch.cuda.is_available():raise RuntimeError('CUDA access required')
    torch.set_num_threads(4);ck=load_checkpoint(checkpoint);cfg=ck['config']
    if ck['pida_da']['version']!=4:raise ValueError('Expected v4 checkpoint')
    manifest=Path(ck['manifest']);split=ck['split'];rows=validate_manifest(manifest,split,verified=manifest.with_name('verified_pairs.json'))
    if ck['data_snapshot']!=snapshot(rows,split):raise ValueError('Data changed')
    val=[r for r in rows if r['case_id'] in split['val']];counts=defaultdict(int);samples=[]
    for spec in ck['validation_samples']:
        c=spec['case_id']
        if c not in split['val']:raise ValueError('Non-val sample')
        if counts[c]<per_case:samples.append(spec);counts[c]+=1
    data=PatchDataset(val,cfg,2,0,len(samples),samples);model=model_from_checkpoint(ck).cuda().eval()
    parent=model_from_checkpoint(load_checkpoint(ck['initialization']['path'],False)).cuda().eval();pida=model.pida_da
    original_warp=pida_flow_v4.warp_prior;orig_scale=pida.forward_scale;orig_refine=pida.refine_output
    original_da={s:b.da.forward for s,b in pida.scales.items()};capture={}
    def observed_warp(prior,flow):
        result=original_warp(prior,flow);capture['warp']=result.detach();capture['flow']=flow.detach();return result
    def observed_gate(m,inputs,output):capture['gate']=output[:,3].detach().float().tanh()
    def observed_base(m,inputs):capture['base']=inputs[1].detach().float()
    def disable_gate(m,inputs,output):
        y=output.clone();y[:,3:4]=0.;return y
    def zero_da(scale,block):
        def call(target,prior,features):
            n,_,h,w=features.shape; a=features.new_zeros(n,block.da.out_channels,h,w)
            return (a,features.new_zeros(n,3,h,w)) if scale=='1' else a
        return call
    def no_module(source,features,scale):
        b,c,t,z,h,w=features.shape;return features,features.new_zeros(b,pida.scales[str(scale)].da.out_channels+(3 if scale==1 else 0),t,z,h,w)
    results=[];peak=(cfg['loss']['window'][1]-cfg['loss']['window'][0])/cfg['normalization']['scale']
    try:
        for i in range(len(data)):
            item=data[i];x=item['input'][None].cuda();gt=item['target'][None].cuda();valid=item['valid'][None].cuda();capture.clear()
            with torch.inference_mode(),torch.autocast('cuda',enabled=cfg['amp']):
                for s,block in pida.scales.items():block.da.forward=original_da[s]
                pida.forward_scale=orig_scale;pida.refine_output=orig_refine;pida_flow_v4.warp_prior=observed_warp
                handle=pida.output_refiner.motion_gate.register_forward_hook(observed_gate)
                base_handle=pida.output_refiner.register_forward_pre_hook(observed_base)
                try: pred=forward_volume(model,x).float()
                finally:handle.remove();base_handle.remove();pida_flow_v4.warp_prior=original_warp
                observed=capture.copy();handle=pida.output_refiner.motion_gate.register_forward_hook(disable_gate)
                try:blend_off=forward_volume(model,x).float()
                finally:handle.remove()
                for s,block in pida.scales.items():block.da.forward=zero_da(s,block)
                da_off=forward_volume(model,x).float()
                pida.forward_scale=no_module;pida.refine_output=lambda source,pred,aligned:pred
                module_off=forward_volume(model,x).float();base=forward_volume(parent,x).float()
            def psnr(y):return 10*math.log10(peak**2/max(float((y-gt)[valid].square().mean()),1e-20))
            row={'case_id':item['case_id'],'origin':item['origin'].tolist(),'psnr_v4':psnr(pred),'psnr_blend_off':psnr(blend_off),
                'psnr_da_off':psnr(da_off),'psnr_module_off':psnr(module_off),'psnr_parent':psnr(base),
                'psnr_raw_prior':psnr(x[:,1:2]),'psnr_warped_prior':psnr(observed['warp']),
                'gate_abs_mean':float(observed['gate'].abs().mean()),'gate_mean':float(observed['gate'].mean()),
                'flow_rms_zyx':[float(observed['flow'][:,j].float().square().mean().sqrt()) for j in range(3)],
                'image_blend_rms':float((pred-blend_off).square().mean().sqrt())}
            # Compare learned local gate against the ideal shifted reference and
            # the *actually warped* reference. Both GT-dependent quantities are
            # diagnostics only, never part of inference.
            ideal=oracle_targets(observed['base'],x[:,1:2],gt,valid,tuple(cfg['loss'].get('prior_block',[4,16,16])),cfg['loss'].get('prior_shift',4))
            current=oracle_targets(observed['base'],observed['warp'],gt,valid,tuple(cfg['loss'].get('prior_block',[4,16,16])),0)
            gate=observed['gate'].reshape_as(gt)[valid];target_ideal=ideal['alpha'][valid];target_current=current['alpha'][valid]
            def corr(a,b):
                a=a-a.mean();b=b-b.mean();return float((a*b).mean()/(a.square().mean().sqrt()*b.square().mean().sqrt()).clamp_min(1e-8))
            row.update(gate_quantiles=torch.quantile(gate,gate.new_tensor([.1,.5,.9])).cpu().tolist(),
                gate_ideal_mean=float(target_ideal.mean()),gate_current_mean=float(target_current.mean()),
                gate_ideal_mae=float((gate-target_ideal).abs().mean()),gate_current_mae=float((gate-target_current).abs().mean()),
                gate_ideal_correlation=corr(gate,target_ideal),gate_current_correlation=corr(gate,target_current))
            row.update(blend_delta_db=row['psnr_v4']-row['psnr_blend_off'],da_delta_db=row['psnr_v4']-row['psnr_da_off'],
                       module_delta_db=row['psnr_v4']-row['psnr_module_off'],parent_delta_db=row['psnr_v4']-row['psnr_parent']);results.append(row);print(row,flush=True)
    finally:
        pida_flow_v4.warp_prior=original_warp;pida.forward_scale=orig_scale;pida.refine_output=orig_refine
        for s,block in pida.scales.items():block.da.forward=original_da[s]
    groups=defaultdict(list)
    for row in results:groups[row['case_id']].append(row)
    keys=[k for k in results[0] if k.startswith('psnr') or k.endswith('delta_db') or k in ('gate_abs_mean','gate_mean','image_blend_rms','gate_ideal_mean','gate_current_mean','gate_ideal_mae','gate_current_mae','gate_ideal_correlation','gate_current_correlation')]
    means={k:float(np.mean([np.mean([r[k] for r in g]) for g in groups.values()])) for k in keys}
    out.parent.mkdir(parents=True,exist_ok=True);atomic_json(out,{'scope':'fixed validation crops; component-off inference only','epoch':ck['completed_epoch'],
        'checkpoint_sha256':sha256(checkpoint),'scan_equal_crop_means':means,'crops':results})

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--per-case',type=int,default=1);a=p.parse_args();inspect(a.checkpoint,a.out,a.per_case)
