"""Validation-only oracle diagnostic: physical information available in prior.

Ground truth is used only to measure an optimistic local blend, not to create
predictions for deployment, training samples, or test-set results.
"""
import argparse
from collections import defaultdict
import math
from pathlib import Path
import numpy as np
import torch
from rstar4d.data.contracts import validate_manifest,snapshot
from rstar4d.data.sampling import PatchDataset
from rstar4d.models import model_from_checkpoint,forward_volume
from rstar4d.training.checkpoint import load_checkpoint
from rstar4d.utils.io import atomic_json,sha256


def _optimal(e,d):
    a=float(np.dot(e,e)); b=float(np.dot(e,d)); c=float(np.dot(d,d))
    alpha=max(0.,min(1.,-b/max(c,1e-20)))
    return alpha,max(0.,a+2*alpha*b+alpha*alpha*c)


def oracle_prior_blend(base,prior,target,valid,peak,block=(4,16,16),shift=0):
    if any(a.shape!=target.shape for a in (base,prior,valid)) or base.ndim!=4:raise ValueError('Expected matching TZYX')
    valid=valid.astype(bool,copy=False);count=int(valid.sum())
    if not count:raise ValueError('Empty mask')
    e=(base-target)[valid].astype(np.float64);d=(prior-base)[valid].astype(np.float64)
    alpha,global_sse=_optimal(e,d);base_sse=float(np.dot(e,e));prior_sse=float(np.dot(e+d,e+d))
    t,z,h,w=base.shape; bz,by,bx=block
    shifts=[(0,0)] if not shift else [(dy,dx) for dy in (-shift,0,shift) for dx in (-shift,0,shift)]
    # The reference is static in the actual task. For the diagnostic allow
    # arbitrary per-phase reference values too, without a wraparound boundary.
    local=0.;local_shift=0.;alphas=[]
    for phase in range(t):
        p=prior[phase];pad=np.pad(p,((0,0),(shift,shift),(shift,shift)),mode='edge') if shift else p
        moved=[pad[:,shift+dy:shift+dy+h,shift+dx:shift+dx+w] if shift else p for dy,dx in shifts]
        for zi in range(0,z,bz):
            for yi in range(0,h,by):
                for xi in range(0,w,bx):
                    sl=np.s_[zi:zi+bz,yi:yi+by,xi:xi+bx];m=valid[(phase,)+sl]
                    if not m.any():continue
                    f=base[(phase,)+sl];err=(f-target[(phase,)+sl])[m].astype(np.float64)
                    a,sse=_optimal(err,(p[sl]-f)[m].astype(np.float64));local+=sse;alphas.append(a)
                    if shift: local_shift+=min(_optimal(err,(v[sl]-f)[m].astype(np.float64))[1] for v in moved)
                    else:local_shift+=sse
    def db(sse):return 10*math.log10(peak**2/max(sse/count,1e-20))
    return {'parent_psnr_db':db(base_sse),'static_prior_psnr_db':db(prior_sse),'global_alpha':alpha,
            'global_oracle_psnr_db':db(global_sse),'block_oracle_psnr_db':db(local),
            'block_shift_oracle_psnr_db':db(local_shift),'block_alpha_median':float(np.median(alphas)),
            'block_alpha_mean':float(np.mean(alphas)),'valid_voxels':count}


def inspect(checkpoint,out,per_case,shift):
    if not torch.cuda.is_available():raise RuntimeError('CUDA access required')
    torch.set_num_threads(4);ck=load_checkpoint(checkpoint);cfg=ck['config'];manifest=Path(ck['manifest']);split=ck['split'];rows=validate_manifest(manifest,split,verified=manifest.with_name('verified_pairs.json'))
    if ck['data_snapshot']!=snapshot(rows,split):raise ValueError('Data changed')
    val=[r for r in rows if r['case_id'] in split['val']];samples=[];counts=defaultdict(int)
    for spec in ck['validation_samples']:
        cid=spec['case_id']
        if cid not in split['val']:raise ValueError('Unexpected non-val crop')
        if counts[cid]<per_case:samples.append(spec);counts[cid]+=1
    data=PatchDataset(val,cfg,2,0,len(samples),samples);parent_path=Path(ck['initialization']['path']);parent=model_from_checkpoint(load_checkpoint(parent_path,False)).cuda().eval()
    peak=(cfg['loss']['window'][1]-cfg['loss']['window'][0])/cfg['normalization']['scale'];result=[]
    for i in range(len(data)):
        item=data[i];x=item['input'][None].cuda();gt=item['target'].numpy()[0];valid=item['valid'].numpy()[0]
        with torch.inference_mode(),torch.autocast('cuda',enabled=cfg['amp']):base=forward_volume(parent,x).float().cpu().numpy()[0,0]
        prior=item['input'][1].numpy(); fdk=item['input'][0].numpy();stats=oracle_prior_blend(base,prior,gt,valid,peak=peak,shift=shift)
        err=(fdk-gt)[valid];stats['phase_fdk_psnr_db']=10*math.log10(peak**2/max(float(np.mean(err.astype(np.float64)**2)),1e-20))
        row={'case_id':item['case_id'],'origin':item['origin'].tolist(),**stats};result.append(row);print(row,flush=True)
    grouped=defaultdict(list)
    for row in result:grouped[row['case_id']].append(row)
    names=[k for k in result[0] if k.endswith('_psnr_db') or 'alpha' in k];means={k:float(np.mean([np.mean([r[k] for r in v]) for v in grouped.values()])) for k in names}
    out.parent.mkdir(parents=True,exist_ok=True);atomic_json(out,{'scope':'validation crop diagnostic using GT only to estimate oracle bounds; NOT achievable inference metric','parent_sha256':sha256(parent_path),'sampling_checkpoint_sha256':sha256(checkpoint),'block_zyx':[4,16,16],'local_shift_pixels':shift,'crops':result,'scan_equal_crop_means':means})

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--sampling-checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--per-case',type=int,default=1);p.add_argument('--shift',type=int,default=4);a=p.parse_args();inspect(a.sampling_checkpoint,a.out,a.per_case,a.shift)
