"""Matched-crop component-off diagnostics, not independently retrained ablations."""
import argparse
from collections import defaultdict
import math
import os
from pathlib import Path
import torch
from rstar4d.data.contracts import validate_manifest,snapshot
from rstar4d.data.sampling import PatchDataset
from rstar4d.models import model_from_checkpoint,forward_volume
from rstar4d.models.pida_multiref_v5 import lowpass_volume,neighbor_states
from rstar4d.training.multi_prior_supervision import multi_oracle_targets
from rstar4d.training.checkpoint import load_checkpoint
from rstar4d.utils.io import atomic_json,sha256


def inspect(checkpoint,out,gpu,per_case):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=str(gpu) or not torch.cuda.is_available():raise RuntimeError('GPU visibility mismatch')
    torch.set_num_threads(4);ck=load_checkpoint(checkpoint,False);cfg=ck['config']
    if ck['pida_da']['version']!=7:raise ValueError('Expected v7')
    manifest=Path(ck['manifest']);split=ck['split'];rows=validate_manifest(manifest,split,verified=manifest.with_name('verified_pairs.json'))
    if ck['data_snapshot']!=snapshot(rows,split):raise ValueError('Data changed')
    val=[r for r in rows if str(r['animal_id']) in split['val']];cids={r['case_id'] for r in val};counts=defaultdict(int);samples=[]
    for spec in ck['validation_samples']:
        cid=spec['case_id']
        if cid not in cids:raise ValueError('Non-validation crop')
        if counts[cid]<per_case:samples.append(spec);counts[cid]+=1
    if set(counts)!=cids:raise ValueError('Missing validation scan')
    data=PatchDataset(val,cfg,2,0,len(samples),samples);model=model_from_checkpoint(ck).cuda().eval();pida=model.pida_da
    parent_path=Path(ck['initialization']['path']);parent=model_from_checkpoint(load_checkpoint(parent_path,False)).cuda().eval()
    originals={s:b.da.forward for s,b in pida.scales.items()}
    def zero_da(scale,block):
        def call(target,prior,features):
            n,_,h,w=features.shape;a=features.new_zeros(n,block.da.out_channels,h,w)
            return (a,features.new_zeros(n,3,h,w)) if scale=='1' else a
        return call
    results=[];peak=(cfg['loss']['window'][1]-cfg['loss']['window'][0])/cfg['normalization']['scale']
    for i in range(len(data)):
        item=data[i];x=item['input'][None].cuda();gt=item['target'][None].cuda();valid=item['valid'][None].cuda()
        with torch.inference_mode(),torch.autocast('cuda',enabled=cfg['amp']):
            pred,aux=forward_volume(model,x,return_aux=True);base=aux['base'].float();g=aux['gates'].float();warp=aux['warps'].float();delta=warp-base
            low=lowpass_volume(delta[:,:1]);static=g[:,:1]*low+g[:,1:2]*(delta[:,:1]-low);temporal=(g[:,2:]*delta[:,1:]).sum(1,keepdim=True)
            pred=pred.float();static_off=pred-static;temporal_off=pred-temporal;blend_off=pred-static-temporal
            common=aux['common_residual'].float();phase=aux['phase_residual'].float();pre=aux['pre_residual'].float()
            common_off=pred-common;phase_off=pred-phase;residual_off=pred-common-phase
            try:
                for s,block in pida.scales.items():block.da.forward=zero_da(s,block)
                da_off=forward_volume(model,x).float()
            finally:
                for s,block in pida.scales.items():block.da.forward=originals[s]
            try:
                model.pida_da=None;module_off=forward_volume(model,x).float()
            finally:model.pida_da=pida
            original=forward_volume(parent,x).float()
        def psnr(y):return 10*math.log10(peak**2/max(float((y-gt)[valid].square().mean()),1e-20))
        current=multi_oracle_targets(base,warp,gt,valid,tuple(cfg['loss']['prior_block']),0,0)
        prev,nxt=neighbor_states(base);ideal=multi_oracle_targets(base,torch.cat((x[:,1:2],prev,nxt),1),gt,valid,
            tuple(cfg['loss']['prior_block']),cfg['loss']['prior_shift'],cfg['loss']['prior_z_shift'])
        def corr(a,b):
            a=a-a.mean();b=b-b.mean();return float((a*b).mean()/(a.square().mean().sqrt()*b.square().mean().sqrt()).clamp_min(1e-8))
        row={'case_id':item['case_id'],'origin':item['origin'].tolist(),'psnr_v7':psnr(pred),'psnr_static_off':psnr(static_off),
            'psnr_temporal_off':psnr(temporal_off),'psnr_blend_off':psnr(blend_off),'psnr_da_off':psnr(da_off),
            'psnr_module_off':psnr(module_off),'psnr_parent':psnr(original),'psnr_preblend':psnr(base),'psnr_warped_static':psnr(warp[:,:1]),
            'psnr_raw_static':psnr(x[:,1:2]),'psnr_warped_prev':psnr(warp[:,1:2]),'psnr_warped_next':psnr(warp[:,2:3]),
            'psnr_common_off':psnr(common_off),'psnr_phase_off':psnr(phase_off),'psnr_residual_off':psnr(residual_off),'psnr_pre_residual':psnr(pre)}
        mask=valid.float();error=gt-pre;common_target=(error*mask).sum(2,keepdim=True)/mask.sum(2,keepdim=True).clamp_min(1);phase_target=error-common_target
        row.update(common_target_rms=float(common_target.expand_as(gt)[valid].square().mean().sqrt()),
            phase_target_rms=float(phase_target[valid].square().mean().sqrt()),common_pred_rms=float(common[valid].square().mean().sqrt()),
            phase_pred_rms=float(phase[valid].square().mean().sqrt()),common_correlation=corr(common[valid],common_target.expand_as(gt)[valid]),
            phase_correlation=corr(phase[valid],phase_target[valid]))
        for j,name in enumerate(('low','high','previous','next')):
            a=g[:,j:j+1][valid];b=current['gates'][:,j:j+1][valid];c=ideal['gates'][:,j:j+1][valid]
            row.update({f'gate_{name}_mean':float(a.mean()),f'gate_{name}_current_mean':float(b.mean()),f'gate_{name}_ideal_mean':float(c.mean()),
                f'gate_{name}_mae':float((a-b).abs().mean()),f'gate_{name}_correlation':corr(a,b)})
        for name in ('static','temporal','blend','da','module','common','phase','residual'):
            row[f'{name}_delta_db']=row['psnr_v7']-row[f'psnr_{name}_off']
        row['parent_delta_db']=row['psnr_v7']-row['psnr_parent'];results.append(row);print(row,flush=True)
    grouped=defaultdict(list)
    for row in results:grouped[row['case_id']].append(row)
    keys=[k for k in results[0] if k.startswith(('psnr','gate','common','phase')) or k.endswith('_delta_db')]
    means={k:sum(sum(row[k] for row in g)/len(g) for g in grouped.values())/len(grouped) for k in keys}
    out.parent.mkdir(parents=True,exist_ok=True);atomic_json(out,{'scope':'fixed validation crop component-off inference diagnostics, not independent retraining',
        'epoch':ck.get('completed_epoch'),'checkpoint_sha256':sha256(checkpoint),'scan_equal_crop_means':means,'crops':results})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--gpu',type=int,required=True);p.add_argument('--per-case',type=int,default=1);a=p.parse_args();inspect(a.checkpoint,a.out,a.gpu,a.per_case)
