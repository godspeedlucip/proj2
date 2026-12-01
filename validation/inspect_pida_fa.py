"""Validation-only diagnostic for PIDA-FA v3, separating DA and full FA effects."""
import argparse
from collections import defaultdict
import math
from pathlib import Path
import numpy as np
import torch
from rstar4d.data.contracts import validate_manifest,snapshot
from rstar4d.data.sampling import PatchDataset
from rstar4d.models import model_from_checkpoint,forward_volume,pida_v2
from rstar4d.training.checkpoint import load_checkpoint
from rstar4d.utils.io import atomic_json,sha256


def inspect(checkpoint,out,per_case):
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    torch.set_num_threads(4);ck=load_checkpoint(checkpoint);cfg=ck['config']
    if ck['pida_da']['version']!=3:raise ValueError('Expected v3 checkpoint')
    manifest=Path(ck['manifest']);split=ck['split'];rows=validate_manifest(manifest,split,verified=manifest.with_name('verified_pairs.json'))
    if ck['data_snapshot']!=snapshot(rows,split):raise ValueError('Data changed')
    val=[r for r in rows if r['case_id'] in split['val']];counts=defaultdict(int);samples=[]
    for spec in ck['validation_samples']:
        c=spec['case_id']
        if c not in split['val']:raise ValueError('Unexpected non-val sample')
        if counts[c]<per_case:samples.append(spec);counts[c]+=1
    data=PatchDataset(val,cfg,2,0,len(samples),samples)
    model=model_from_checkpoint(ck).cuda().eval();parent=model_from_checkpoint(load_checkpoint(ck['initialization']['path'],False)).cuda().eval()
    pida=model.pida_da; orig_match=pida_v2.calibrated_match; orig_scale=pida.forward_scale;orig_refine=pida.refine_output
    orig_da={name:block.da.forward for name,block in pida.scales.items()}
    strengths=defaultdict(list);da_rms=defaultdict(list);fa_rms=defaultdict(list);refine_rms=[]
    def rms(x):return x.float().square().mean().sqrt()
    def match(q,k,**kw):
        ix,s=orig_match(q,k,**kw);name={0:'4',4:'2',3:'1'}[kw['radius']];strengths[name].append(s.detach().cpu().numpy().ravel());return ix,s
    def observed(source,features,scale):
        f,a=orig_scale(source,features,scale);denom=rms(features).clamp_min(1e-8)
        da_rms[str(scale)].append(float(rms(a)/denom));fa_rms[str(scale)].append(float(rms(f-features)/denom));return f,a
    def observed_refinement(source,pred,aligned):
        refined=orig_refine(source,pred,aligned);refine_rms.append(float(rms(refined-pred)));return refined
    def zero_da(block):
        def forward(target,prior,features):
            n,_,h,w=features.shape;return features.new_zeros(n,block.da.out_channels,h,w)
        return forward
    def no_module(source,features,scale):
        b,_,t,z,h,w=features.shape;return features,features.new_zeros(b,pida.scales[str(scale)].da.out_channels,t,z,h,w)
    results=[]; peak=(cfg['loss']['window'][1]-cfg['loss']['window'][0])/cfg['normalization']['scale']
    try:
        for i in range(len(data)):
            item=data[i];x=item['input'][None].cuda();gt=item['target'][None].cuda();valid=item['valid'][None].cuda()
            with torch.inference_mode(),torch.autocast('cuda',enabled=cfg['amp']):
                pida_v2.calibrated_match=match;pida.forward_scale=observed;pida.refine_output=observed_refinement
                for name,block in pida.scales.items():block.da.forward=orig_da[name]
                pred=forward_volume(model,x).float()
                pida_v2.calibrated_match=orig_match;pida.forward_scale=orig_scale;pida.refine_output=orig_refine
                for block in pida.scales.values():block.da.forward=zero_da(block)
                da_off=forward_volume(model,x).float()
                pida.forward_scale=no_module;pida.refine_output=lambda source,pred,aligned:pred
                module_off=forward_volume(model,x).float();base=forward_volume(parent,x).float()
            def psnr(y):return 10*math.log10(peak**2/max(float((y-gt)[valid].square().mean()),1e-20))
            row={'case_id':item['case_id'],'origin':item['origin'].tolist(),'psnr_v3':psnr(pred),'psnr_da_off':psnr(da_off),'psnr_module_off':psnr(module_off),'psnr_parent':psnr(base)}
            row.update(da_delta_db=row['psnr_v3']-row['psnr_da_off'],module_delta_db=row['psnr_v3']-row['psnr_module_off'],parent_delta_db=row['psnr_v3']-row['psnr_parent']);results.append(row);print(row,flush=True)
    finally:
        pida_v2.calibrated_match=orig_match;pida.forward_scale=orig_scale;pida.refine_output=orig_refine
        for name,block in pida.scales.items():block.da.forward=orig_da[name]
    by_scale={s:{'strength_quantiles_10_50_90':np.quantile(np.concatenate(values),[.1,.5,.9]).tolist(),
                 'da_to_decoder_rms':da_rms[s],'fa_residual_to_decoder_rms':fa_rms[s]} for s,values in strengths.items()}
    grouped=defaultdict(list)
    for row in results:grouped[row['case_id']].append(row)
    aggregate={key:float(np.mean([np.mean([r[key] for r in v]) for v in grouped.values()])) for key in results[0] if key.startswith('psnr') or key.endswith('delta_db')}
    out.parent.mkdir(parents=True,exist_ok=True);atomic_json(out,{'scope':'fixed validation crops only; inference branch-off diagnostic',
            'checkpoint_sha256':sha256(checkpoint),'epoch':ck['completed_epoch'],'by_scale':by_scale,
            'output_refinement_rms_normalized':refine_rms,'scan_equal_crop_means':aggregate,'crops':results})

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--per-case',type=int,default=1);a=p.parse_args()
    if a.per_case<1:p.error('--per-case must be positive')
    inspect(a.checkpoint,a.out,a.per_case)
