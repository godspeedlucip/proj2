"""Separate shared temporal error and static-prior mean reconstruction headroom.

All matching and fixed transfers use observable mean images; GT is used only
for measured metrics and explicit oracle estimates on validation crops.
"""
import argparse
from collections import defaultdict
from itertools import product
import math
import os
from pathlib import Path
import torch
from torch.nn import functional as F
from validation.inspect_alignment_ceiling import box_gain
from rstar4d.data.contracts import validate_manifest,snapshot
from rstar4d.data.sampling import PatchDataset
from rstar4d.models import model_from_checkpoint,forward_volume
from rstar4d.training.checkpoint import load_checkpoint
from rstar4d.utils.io import atomic_json,sha256


@torch.no_grad()
def common_prior_ceiling(base,prior,fdk,target,valid,peak,block=(4,16,16),xy=4,zshift=2):
    if base.ndim!=4 or any(a.shape!=base.shape for a in (prior,fdk,target,valid)) or not valid.any():raise ValueError('Expected TZYX and valid voxels')
    dtype=torch.float64 if base.device.type=='cpu' else torch.float32
    base,prior,fdk,gt,mask=[a.to(dtype) for a in (base,prior,fdk,target,valid)];t,z,h,w=base.shape
    count=mask.sum(0,keepdim=True).unsqueeze(0);num=count.sum();den=count.clamp_min(1)
    def obs(v):return v.mean(0,keepdim=True).unsqueeze(0)
    base_obs=obs(base);prior_obs=obs(prior);fdk_obs=obs(fdk)
    err=base-gt;common=(err*mask).sum(0,keepdim=True).unsqueeze(0)/den
    gt_mean=(gt*mask).sum(0,keepdim=True).unsqueeze(0)/den
    total=(err.square()*mask).sum();common_sse=(common.square()*count).sum()
    ks=tuple(min(a,b) for a,b in zip(block,(z,h,w)))
    def obs_pool(v):return F.avg_pool3d(v,ks,stride=ks,ceil_mode=True,count_include_pad=False)
    def pool(v):return obs_pool(v*count)
    vol=torch.ones((1,1,1,1,1),device=base.device,dtype=dtype)
    for axis,(size,k) in enumerate(zip((z,h,w),ks),2):
        lengths=(size-torch.arange(0,size,k,device=base.device)).clamp_max(k).to(dtype);shape=[1]*5;shape[axis]=len(lengths);vol=vol*lengths.reshape(shape)
    zero=torch.zeros_like(pool(common.square()));base_mean=obs_pool(base_obs);base_var=(obs_pool(base_obs.square())-base_mean.square()).clamp_min(0)
    shifts=[(0,0,0)]+[s for s in product(sorted({-zshift,0,zshift}),sorted({-xy,0,xy}),sorted({-xy,0,xy})) if s!=(0,0,0)]
    def lowpass(v):return F.avg_pool3d(F.pad(v,(2,2,2,2,1,1),mode='replicate'),(3,5,5),stride=1)
    def analyze(ref):
        padded=F.pad(ref,(xy,xy,xy,xy,zshift,zshift),mode='replicate') if xy or zshift else ref
        best=zero;raw=zero;raw_bands=zero;best_ncc=zero;fixed=zero;global_gain=0.;alpha_global=0.
        best_cost=torch.full_like(zero,float('inf'))
        for dz,dy,dx in shifts:
            moved=padded[...,zshift+dz:zshift+dz+z,xy+dy:xy+dy+h,xy+dx:xy+dx+w];delta=moved-base_obs
            dot=pool(common*delta);norm=pool(delta.square());alpha=(-dot/norm.clamp_min(1e-12)).clamp(0,1)
            gain=(-2*alpha*dot-alpha.square()*norm).clamp_min(0)
            low=lowpass(delta);high=delta-low;bands=torch.maximum(gain,box_gain(pool(low.square()),pool(low*high),pool(high.square()),pool(common*low),pool(common*high)))
            best=torch.maximum(best,bands)
            if (dz,dy,dx)==(0,0,0):
                raw=gain;raw_bands=bands;fixed=-.5*dot-.0625*norm
                dd=float((dot*vol).sum());nn=float((norm*vol).sum());alpha_global=max(0.,min(1.,-dd/max(nn,1e-12)));global_gain=max(0.,-2*alpha_global*dd-alpha_global**2*nn)
            ref_mean=obs_pool(moved);ref_var=(obs_pool(moved.square())-ref_mean.square()).clamp_min(0);cov=obs_pool(moved*base_obs)-ref_mean*base_mean
            corr=(cov/(ref_var*base_var).sqrt().clamp_min(1e-8)).clamp(-1,1);corr=torch.where((ref_var>1e-8)&(base_var>1e-8),corr,zero)
            cost=1-corr+1e-4*obs_pool(delta.square());choose=cost<best_cost-1e-12;best_cost=torch.where(choose,cost,best_cost);best_ncc=torch.where(choose,bands,best_ncc)
        return {'raw':raw,'raw_bands':raw_bands,'shift_bands':best,'visible_ncc_bands':best_ncc,'fixed25':fixed,'global_gain':global_gain,'global_alpha':alpha_global}
    p=analyze(prior_obs);f=analyze(fdk_obs)
    gain={'parent':0.,'perfect_common_oracle':float(common_sse)}
    for name,ref in (('prior',p),('fdk',f)):
        for key in ('raw','raw_bands','shift_bands','visible_ncc_bands','fixed25'):
            label='common_'+name+'_'+key+('' if key=='fixed25' else '_oracle')
            gain[label]=float((ref[key]*vol).sum())
        gain['common_'+name+'_global_oracle']=ref['global_gain']
    gain['common_prior_or_fdk_shift_bands_oracle']=float((torch.maximum(p['shift_bands'],f['shift_bands'])*vol).sum())
    mse={k+'_psnr_db':max((float(total)-v)/float(num),1e-20) for k,v in gain.items()}
    mse.update({'host_mean_psnr_db':max(float(((base_obs-gt_mean).square()*count).sum()/num),1e-20),
                'prior_mean_psnr_db':max(float(((prior_obs-gt_mean).square()*count).sum()/num),1e-20),
                'fdk_mean_psnr_db':max(float(((fdk_obs-gt_mean).square()*count).sum()/num),1e-20)})
    return {**{k:10*math.log10(peak**2/v) for k,v in mse.items()},'mse':mse,'valid_voxels':int(num),'common_error_fraction':float(common_sse/total.clamp_min(1e-12)),
            'prior_global_alpha':p['global_alpha'],'fdk_global_alpha':f['global_alpha']}


def inspect(checkpoint,out,gpu):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=str(gpu) or not torch.cuda.is_available():raise RuntimeError('GPU visibility mismatch')
    torch.set_num_threads(4);ck=load_checkpoint(checkpoint,False);cfg=ck['config'];manifest=Path(ck['manifest']);split=ck['split'];rows=validate_manifest(manifest,split,verified=manifest.with_name('verified_pairs.json'))
    if ck['data_snapshot']!=snapshot(rows,split):raise ValueError('Data mismatch')
    val=[r for r in rows if str(r['animal_id']) in split['val']];samples=ck['validation_samples'];ids={r['case_id'] for r in val}
    if {s['case_id'] for s in samples}!=ids or len(samples)!=12:raise ValueError('Expected locked 12 validation crops')
    dataset=PatchDataset(val,cfg,2,0,len(samples),samples);model=model_from_checkpoint(ck).cuda().eval();peak=(cfg['loss']['window'][1]-cfg['loss']['window'][0])/cfg['normalization']['scale'];result=[]
    for i in range(len(dataset)):
        item=dataset[i];x=item['input'][None].cuda();gt=item['target'][0].cuda();valid=item['valid'][0].cuda()
        with torch.inference_mode(),torch.autocast('cuda',enabled=cfg['amp']):base=forward_volume(model,x)[0,0].float()
        row={'case_id':item['case_id'],'origin':item['origin'].tolist(),**common_prior_ceiling(base,x[0,1],x[0,0],gt,valid,peak)};result.append(row);print({k:v for k,v in row.items() if k!='mse'},flush=True)
    grouped=defaultdict(list)
    for row in result:grouped[row['case_id']].append(row)
    keys=list(result[0]['mse']);cases={cid:{k:10*math.log10(peak**2/max(sum(r['mse'][k]*r['valid_voxels'] for r in rs)/sum(r['valid_voxels'] for r in rs),1e-20)) for k in keys} for cid,rs in grouped.items()}
    means={k:sum(r[k] for r in cases.values())/len(cases) for k in keys}
    out.parent.mkdir(parents=True,exist_ok=True);atomic_json(out,{'scope':'12 matched validation crops; phase-mean image metrics separate; GT-assisted gate/shift/perfect common metrics are oracle only',
        'checkpoint_sha256':sha256(checkpoint),'case_psnr':cases,'scan_equal_pooled_psnr_db':means,'crops':result,
        'delta_vs_parent_db':{k:v-means['parent_psnr_db'] for k,v in means.items() if not k.endswith('_mean_psnr_db')}})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--gpu',type=int,required=True);a=p.parse_args();inspect(a.checkpoint,a.out,a.gpu)
