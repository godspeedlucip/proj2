"""Validation-only optimistic bounds for different reference-transfer mechanisms.

These are GT-assisted diagnostics, not predictions, training inputs, or test
metrics. All references are available from the original paired reconstruction.
"""
import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path
import math
import os
import torch
from torch.nn import functional as F
from rstar4d.data.contracts import validate_manifest,snapshot
from rstar4d.data.sampling import PatchDataset
from rstar4d.models import model_from_checkpoint,forward_volume
from rstar4d.training.checkpoint import load_checkpoint
from rstar4d.utils.io import atomic_json,sha256


def box_gain(a,b,c,d,e):
    """Maximum MSE reduction from x*u+y*v with x,y in [0,1]."""
    def gain(x,y):return -a*x.square()-2*b*x*y-c*y.square()-2*d*x-2*e*y
    z=torch.zeros_like(a);o=torch.ones_like(a);eps=1e-12
    candidates=[gain(z,(-e/c.clamp_min(eps)).clamp(0,1)),gain(o,(-(e+b)/c.clamp_min(eps)).clamp(0,1)),
                gain((-d/a.clamp_min(eps)).clamp(0,1),z),gain((-(d+b)/a.clamp_min(eps)).clamp(0,1),o)]
    det=a*c-b.square();x=(b*e-c*d)/det.clamp_min(eps);y=(b*d-a*e)/det.clamp_min(eps)
    feasible=(det>eps)&(x>=0)&(x<=1)&(y>=0)&(y<=1)
    candidates.append(torch.where(feasible,gain(x.clamp(0,1),y.clamp(0,1)),z))
    return torch.stack(candidates).amax(0).clamp_min(0)


def temporal_neighbor(volume,lag,cyclic):
    if cyclic:return volume.roll(lag,dims=0)
    idx=(torch.arange(volume.shape[0],device=volume.device)-lag).clamp(0,volume.shape[0]-1)
    return volume.index_select(0,idx)


@torch.no_grad()
def diagnostic(base,prior,target,valid,peak,block=(4,16,16),xy=4,zshift=2,cyclic=False):
    if base.ndim!=4 or any(v.shape!=base.shape for v in (prior,target,valid)):
        raise ValueError('Expected matching TZYX tensors')
    if not valid.any() or xy<0 or zshift<0 or len(block)!=3 or min(block)<1:raise ValueError('Invalid diagnostic geometry')
    dtype=torch.float64 if base.device.type=='cpu' else torch.float32
    base,prior,gt,mask=[v.to(dtype).unsqueeze(1) for v in (base,prior,target,valid)]
    err=base-gt;t,_,z,h,w=err.shape;ks=tuple(min(a,b) for a,b in zip(block,(z,h,w)))
    def pool(x):return F.avg_pool3d(x*mask,ks,stride=ks,ceil_mode=True,count_include_pad=False)
    volume=torch.ones((1,1,1,1,1),device=base.device,dtype=dtype)
    for axis,(size,k) in enumerate(zip((z,h,w),ks),2):
        lengths=torch.arange(0,size,k,device=base.device);lengths=(size-lengths).clamp_max(k).to(dtype)
        shape=[1]*5;shape[axis]=len(lengths);volume=volume*lengths.reshape(shape)
    ps=pool(err.square());sse=(ps*volume).sum();count=mask.sum()
    def score(gain):return 10*math.log10(peak**2/max(float((sse-(gain*volume).sum()).clamp_min(0)/count),1e-20))
    def single(d):
        dot=pool(err*d);norm=pool(d.square());alpha=(-dot/norm.clamp_min(1e-12)).clamp(0,1)
        return (-2*alpha*dot-alpha.square()*norm).clamp_min(0)
    def lowpass(v):return F.avg_pool3d(F.pad(v,(2,2,2,2,1,1),mode='replicate'),(3,5,5),stride=1)
    def shifts(v):
        padded=F.pad(v,(xy,xy,xy,xy,zshift,zshift),mode='replicate') if xy or zshift else v
        for az,ay,ax in product(sorted({-zshift,0,zshift}),sorted({-xy,0,xy}),sorted({-xy,0,xy})):
            yield (az,ay,ax),padded[...,zshift+az:zshift+az+z,xy+ay:xy+ay+h,xy+ax:xy+ax+w]
    zero=torch.zeros_like(ps);raw=single(prior-base);best_xy=zero;best3=zero;best_bands=zero
    for (dz,dy,dx),moved in shifts(prior):
        delta=moved-base;gain=single(delta);best3=torch.maximum(best3,gain)
        if dz==0:best_xy=torch.maximum(best_xy,gain)
        low=lowpass(delta);high=delta-low
        gain_bands=box_gain(pool(low.square()),pool(low*high),pool(high.square()),pool(err*low),pool(err*high))
        best_bands=torch.maximum(best_bands,torch.maximum(gain,gain_bands))
    temporal_unshifted=zero;temporal_shifted=zero
    for lag in (-1,1):
        reference=temporal_neighbor(base,lag,cyclic)
        temporal_unshifted=torch.maximum(temporal_unshifted,single(reference-base))
        for _,moved in shifts(reference):temporal_shifted=torch.maximum(temporal_shifted,single(moved-base))
    common=(err*mask).sum(0,keepdim=True)/mask.sum(0,keepdim=True).clamp_min(1)
    common_sse=(common.square()*mask).sum();varying_sse=((err-common).square()*mask).sum()
    return {'parent_psnr_db':score(zero),'prior_raw_oracle_psnr_db':score(raw),
            'prior_xy_shift_oracle_psnr_db':score(best_xy),'prior_3d_shift_oracle_psnr_db':score(best3),
            'prior_3d_shift_two_band_oracle_psnr_db':score(best_bands),'temporal_unshifted_oracle_psnr_db':score(temporal_unshifted),
            'temporal_shift_oracle_psnr_db':score(temporal_shifted),
            'static_or_temporal_oracle_psnr_db':score(torch.maximum(best_bands,temporal_shifted)),
            'temporal_common_error_fraction':float(common_sse/sse.clamp_min(1e-12)),
            'temporal_varying_error_fraction':float(varying_sse/sse.clamp_min(1e-12))}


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
    topologies={r['case_id']:r['metadata']['temporal_topology'] for r in val}
    dataset=PatchDataset(val,cfg,2,0,len(samples),samples);model=model_from_checkpoint(ck).cuda().eval()
    peak=(cfg['loss']['window'][1]-cfg['loss']['window'][0])/cfg['normalization']['scale'];results=[]
    for i in range(len(dataset)):
        item=dataset[i];input=item['input'][None].cuda();gt=item['target'][0].cuda();valid=item['valid'][0].cuda()
        with torch.inference_mode(),torch.autocast('cuda',enabled=cfg['amp']):base=forward_volume(model,input)[0,0].float()
        scores=diagnostic(base,input[0,1],gt,valid,peak,xy=xy,zshift=zshift,cyclic=topologies[item['case_id']]=='cyclic')
        row={'case_id':item['case_id'],'origin':item['origin'].tolist(),**scores};results.append(row);print(row,flush=True)
    grouped=defaultdict(list)
    for row in results:grouped[row['case_id']].append(row)
    names=[k for k in results[0] if k.endswith('_psnr_db') or k.endswith('_fraction')]
    means={k:sum(sum(row[k] for row in v)/len(v) for v in grouped.values())/len(grouped) for k in names}
    out.parent.mkdir(parents=True,exist_ok=True);atomic_json(out,{'scope':'GT-assisted validation-crop oracle only; not attainable inference or test PSNR',
        'checkpoint_sha256':sha256(checkpoint),'block_zyx':[4,16,16],'shift_step_zyx':[zshift,xy,xy],'temporal_topologies':topologies,
        'crops':results,'scan_equal_crop_means':means,'delta_vs_parent':{k:v-means['parent_psnr_db'] for k,v in means.items() if k.endswith('_psnr_db')}})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--gpu',type=int,required=True);p.add_argument('--per-case',type=int,default=1);p.add_argument('--xy',type=int,default=4);p.add_argument('--zshift',type=int,default=2);args=p.parse_args()
    inspect(args.checkpoint,args.out,args.gpu,args.per_case,args.xy,args.zshift)
