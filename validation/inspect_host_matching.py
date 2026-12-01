"""Validation-only separation of observable alignment and GT-assisted gating.

The alignment search uses only available host estimates and references. GT is
used to score resulting geometry and estimate remaining local fusion headroom.
No GT-assisted result is an inference performance claim.
"""
import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path
import math
import os
import torch
from torch.nn import functional as F
from validation.inspect_alignment_ceiling import box_gain,temporal_neighbor
from rstar4d.data.contracts import validate_manifest,snapshot
from rstar4d.data.sampling import PatchDataset
from rstar4d.models import model_from_checkpoint,forward_volume
from rstar4d.training.checkpoint import load_checkpoint
from rstar4d.utils.io import atomic_json,sha256


@torch.no_grad()
def matching_ceiling(base,prior,target,valid,peak,block=(4,16,16),xy=4,zshift=2,cyclic=False):
    if base.ndim!=4 or any(a.shape!=base.shape for a in (prior,target,valid)) or not valid.any():raise ValueError('Expected matching TZYX with nonempty mask')
    dtype=torch.float64 if base.device.type=='cpu' else torch.float32
    base,prior,gt,mask=[x.to(dtype).unsqueeze(1) for x in (base,prior,target,valid)]
    t,_,z,h,w=base.shape;ks=tuple(min(a,b) for a,b in zip(block,(z,h,w)))
    def obs_pool(x):return F.avg_pool3d(x,ks,stride=ks,ceil_mode=True,count_include_pad=False)
    def pool(x):return obs_pool(x*mask)
    volume=torch.ones((1,1,1,1,1),device=base.device,dtype=dtype)
    for axis,(size,k) in enumerate(zip((z,h,w),ks),2):
        lengths=(size-torch.arange(0,size,k,device=base.device)).clamp_max(k).to(dtype)
        shape=[1]*5;shape[axis]=len(lengths);volume=volume*lengths.reshape(shape)
    err=base-gt;err0=pool(err.square());sse=(err0*volume).sum();count=mask.sum();zero=torch.zeros_like(err0)
    # Candidate matching must not depend on target validity, only observable
    # image voxels. The target validity is used for scoring and oracle gates.
    base_mean=obs_pool(base);var_base=(obs_pool(base.square())-base_mean.square()).clamp_min(0)
    shifts=[(0,0,0)]+[v for v in product(sorted({-zshift,0,zshift}),sorted({-xy,0,xy}),sorted({-xy,0,xy})) if v!=(0,0,0)]
    def lowpass(delta):return F.avg_pool3d(F.pad(delta,(2,2,2,2,1,1),mode='replicate'),(3,5,5),stride=1)
    def analyze(ref,static):
        padded=F.pad(ref,(xy,xy,xy,xy,zshift,zshift),mode='replicate') if xy or zshift else ref
        best_gt=zero;unshifted=zero;best_cost=[torch.full_like(zero,float('inf')) for _ in range(2)]
        selected_gain=[zero,zero];selected_fixed=[zero,zero]
        for dz,dy,dx in shifts:
            moved=padded[...,zshift+dz:zshift+dz+z,xy+dy:xy+dy+h,xy+dx:xy+dx+w];delta=moved-base
            dot=pool(err*delta);norm=pool(delta.square());alpha=(-dot/norm.clamp_min(1e-12)).clamp(0,1)
            gain=(-2*alpha*dot-alpha.square()*norm).clamp_min(0)
            if static:
                low=lowpass(delta);high=delta-low
                gain=torch.maximum(gain,box_gain(pool(low.square()),pool(low*high),pool(high.square()),pool(err*low),pool(err*high)))
            fixed=-.5*dot-.0625*norm
            if (dz,dy,dx)==(0,0,0):unshifted=gain
            best_gt=torch.maximum(best_gt,gain)
            # Both costs below are completely independent of GT.
            mean_ref=obs_pool(moved);var_ref=(obs_pool(moved.square())-mean_ref.square()).clamp_min(0)
            cov=obs_pool(base*moved)-base_mean*mean_ref
            corr=(cov/(var_base*var_ref).sqrt().clamp_min(1e-8)).clamp(-1,1)
            corr=torch.where((var_base>1e-8)&(var_ref>1e-8),corr,zero)
            mse=obs_pool(delta.square());costs=(mse,1-corr+1e-4*mse)
            for i,cost in enumerate(costs):
                choose=cost<best_cost[i]-1e-12;best_cost[i]=torch.where(choose,cost,best_cost[i])
                selected_gain[i]=torch.where(choose,gain,selected_gain[i]);selected_fixed[i]=torch.where(choose,fixed,selected_fixed[i])
        return best_gt,unshifted,selected_gain,selected_fixed,best_cost
    refs=[analyze(prior,True),analyze(temporal_neighbor(base,1,cyclic),False),analyze(temporal_neighbor(base,-1,cyclic),False)]
    gains={'parent':zero,'gt_geometry_and_gate_oracle':torch.stack([r[0] for r in refs]).amax(0),
           'unshifted_gate_oracle':torch.stack([r[1] for r in refs]).amax(0)}
    for i,name in enumerate(('host_mse','host_ncc')):
        static=refs[0][2][i];temporal=torch.maximum(refs[1][2][i],refs[2][2][i]);gains[name+'_static_oracle']=static
        gains[name+'_temporal_oracle']=temporal;gains[name+'_oracle']=torch.maximum(static,temporal)
        gains[name+'_static_fixed25']=refs[0][3][i]
        # Select neighboring state by the observable matching cost, then use a
        # fixed predeclared 25% transfer. This is an actual GT-free heuristic.
        gains[name+'_temporal_fixed25']=torch.where(refs[1][4][i]<=refs[2][4][i],refs[1][3][i],refs[2][3][i])
    mse={k+'_psnr_db':max(float((sse-(v*volume).sum()).clamp_min(0)/count),1e-20) for k,v in gains.items()}
    return {**{k:10*math.log10(peak**2/v) for k,v in mse.items()},'mse':mse,'valid_voxels':int(count)}


def inspect(checkpoint,out,gpu,per_case,xy,zshift):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=str(gpu) or not torch.cuda.is_available():raise RuntimeError('GPU visibility mismatch')
    torch.set_num_threads(4);ck=load_checkpoint(checkpoint,False);cfg=ck['config'];manifest=Path(ck['manifest']);split=ck['split']
    rows=validate_manifest(manifest,split,verified=manifest.with_name('verified_pairs.json'))
    if ck['data_snapshot']!=snapshot(rows,split):raise ValueError('Dataset changed')
    val=[r for r in rows if str(r['animal_id']) in split['val']];cids={r['case_id'] for r in val};counts=defaultdict(int);samples=[]
    for spec in ck['validation_samples']:
        cid=spec['case_id']
        if cid not in cids:raise ValueError('Non-validation crop')
        if counts[cid]<per_case:samples.append(spec);counts[cid]+=1
    if set(counts)!=cids:raise ValueError('Missing validation scan')
    topologies={r['case_id']:r['metadata']['temporal_topology'] for r in val};dataset=PatchDataset(val,cfg,2,0,len(samples),samples);model=model_from_checkpoint(ck).cuda().eval();results=[]
    peak=(cfg['loss']['window'][1]-cfg['loss']['window'][0])/cfg['normalization']['scale']
    for i in range(len(dataset)):
        item=dataset[i];x=item['input'][None].cuda();gt=item['target'][0].cuda();valid=item['valid'][0].cuda()
        with torch.inference_mode(),torch.autocast('cuda',enabled=cfg['amp']):base=forward_volume(model,x)[0,0].float()
        stats=matching_ceiling(base,x[0,1],gt,valid,peak,xy=xy,zshift=zshift,cyclic=topologies[item['case_id']]=='cyclic')
        row={'case_id':item['case_id'],'origin':item['origin'].tolist(),**stats};results.append(row);print({k:v for k,v in row.items() if k!='mse'},flush=True)
    grouped=defaultdict(list)
    for row in results:grouped[row['case_id']].append(row)
    keys=list(results[0]['mse']);case_psnr={cid:{k:10*math.log10(peak**2/max(sum(r['mse'][k]*r['valid_voxels'] for r in group)/sum(r['valid_voxels'] for r in group),1e-20)) for k in keys} for cid,group in grouped.items()}
    means={k:sum(case[k] for case in case_psnr.values())/len(case_psnr) for k in keys}
    out.parent.mkdir(parents=True,exist_ok=True);atomic_json(out,{'scope':'validation crops pooled MSE per scan, scan equal; GT oracle rows are optimistic diagnostic, fixed25 rows GT-free heuristic',
        'checkpoint_sha256':sha256(checkpoint),'block_zyx':[4,16,16],'shift_step_zyx':[zshift,xy,xy],'crops':results,'case_psnr':case_psnr,'scan_equal_pooled_psnr_db':means,'delta_vs_parent_db':{k:v-means['parent_psnr_db'] for k,v in means.items()}})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--gpu',type=int,required=True);p.add_argument('--per-case',type=int,default=2);p.add_argument('--xy',type=int,default=4);p.add_argument('--zshift',type=int,default=2);a=p.parse_args();inspect(a.checkpoint,a.out,a.gpu,a.per_case,a.xy,a.zshift)
