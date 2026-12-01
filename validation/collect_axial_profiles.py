"""Stream full train/val volumes into small observable axial profile artifacts.

Features use only host predictions, phase FDK, static prior and image shape;
neither target voxels nor metric validity masks enter features. Labels are
GT-based per-slice host error moments on the requested train/val split only.
"""
import argparse
from datetime import datetime
import fcntl
import math
import os
from pathlib import Path
import numpy as np
import torch
from rstar4d.data.contracts import validate_manifest,snapshot
from rstar4d.models import model_from_checkpoint
from rstar4d.inference.sliding_window import predict_volume
from rstar4d.training.checkpoint import load_checkpoint
from rstar4d.utils.io import atomic_json,read_json,sha256
from validation.evaluate_heart_main import TILE,OVERLAP,read_scan


def observable_profiles(pred,cbct,prior,scale,stride=4):
    if pred.shape!=cbct.shape or pred.ndim!=4 or prior.shape!=pred.shape[1:] or scale<=0 or stride<1:raise ValueError('Invalid observable profile data')
    t,z,y,x=pred.shape;names=['relative_z','distance_to_axial_edge','phase_count','axial_length','height','width']
    stats=('mean','std','q05','q25','q50','q75','q95','negative_fraction','above_peak_fraction')
    for label in ('host','fdk','prior'):names.extend(f'{label}_{stat}' for stat in stats)
    names+=['host_phase_mean_std','fdk_phase_mean_std','host_voxel_temporal_std','fdk_voxel_temporal_std',
            'host_minus_prior_mean','fdk_minus_prior_mean','host_minus_fdk_mean','host_prior_correlation','fdk_prior_correlation']
    result=[]
    def describe(a):
        q=np.quantile(a,[.05,.25,.50,.75,.95]);return [float(a.mean()),float(a.std()),*map(float,q),float((a<0).mean()),float((a>2.5).mean())]
    def corr(a,b):
        a=a.reshape(-1).astype(np.float64);b=b.reshape(-1).astype(np.float64);a-=a.mean();b-=b.mean()
        return float(np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-12))
    for k in range(z):
        p=np.asarray(pred[:,k,::stride,::stride],dtype=np.float32)/scale;f=np.asarray(cbct[:,k,::stride,::stride],dtype=np.float32)/scale;r=np.asarray(prior[k,::stride,::stride],dtype=np.float32)/scale
        rel=(k+.5)/z;row=[rel,min(rel,1-rel),t/10.,z/600.,y/256.,x/256.];row+=describe(p)+describe(f)+describe(r)
        row+=[float(p.mean(axis=(1,2)).std()),float(f.mean(axis=(1,2)).std()),float(p.std(axis=0).mean()),float(f.std(axis=0).mean()),
              float(p.mean()-r.mean()),float(f.mean()-r.mean()),float(p.mean()-f.mean()),corr(p.mean(0),r),corr(f.mean(0),r)]
        result.append(row)
    features=np.asarray(result,dtype=np.float32)
    if features.shape!=(z,len(names)) or not np.isfinite(features).all():raise FloatingPointError('Invalid axial features')
    return names,features


def profile_labels(pred,target,valid,scale):
    if pred.shape!=target.shape or valid.shape!=target.shape or pred.ndim!=4:raise ValueError('Invalid label shapes')
    count=[];bias=[];sse=[]
    for k in range(pred.shape[1]):
        mask=np.asarray(valid[:,k],dtype=bool);n=int(mask.sum());count.append(n)
        if n:
            e=(np.asarray(pred[:,k],dtype=np.float64)-np.asarray(target[:,k],dtype=np.float64))[mask]/scale
            bias.append(float(e.mean()));sse.append(float(np.dot(e,e)))
        else:bias.append(0.);sse.append(0.)
    return np.asarray(count,dtype=np.int64),np.asarray(bias,dtype=np.float64),np.asarray(sse,dtype=np.float64)


def collect(checkpoint,out,gpu,split_name,parts,part):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=str(gpu) or not torch.cuda.is_available():raise RuntimeError('GPU visibility mismatch')
    if split_name not in ('train','val') or not 0<=part<parts:raise ValueError('Invalid split partition')
    torch.set_num_threads(4);ck=load_checkpoint(checkpoint,False);manifest=Path(ck['manifest']);split=ck['split'];rows=validate_manifest(manifest,split,verified=manifest.with_name('verified_pairs.json'))
    if ck['data_snapshot']!=snapshot(rows,split):raise ValueError('Data snapshot mismatch')
    cases=sorted([r for r in rows if str(r['animal_id']) in split[split_name]],key=lambda r:r['case_id'])[part::parts]
    if not cases:raise ValueError('Empty partition')
    out.mkdir(parents=True,exist_ok=True);cd=out/'cases';cd.mkdir(exist_ok=True)
    protocol={'scope':'observable full axial profiles; train and validation only','split':split_name,'parts':parts,'part':part,
              'checkpoint_sha256':sha256(checkpoint),'manifest_sha256':sha256(manifest),'tile_zyx':list(TILE),'overlap_zyx':list(OVERLAP),
              'feature_stride_xy':4,'normalization':ck['normalization'],'script_sha256':sha256(Path(__file__)),'case_ids':[r['case_id'] for r in cases]}
    def publish(phase,**fields):atomic_json(out/'live.json',{'phase':phase,'timestamp':datetime.now().astimezone().isoformat(timespec='seconds'),'pid':os.getpid(),'physical_gpu':gpu,**fields})
    with (out/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);(out/'pid').write_text(f'{os.getpid()}\n')
        if (out/'protocol.json').exists() and read_json(out/'protocol.json')!=protocol:raise ValueError('Different profile collection protocol')
        atomic_json(out/'protocol.json',protocol);model=model_from_checkpoint(ck).cuda().eval();scale=ck['normalization']['scale'];peak=(ck['config']['loss']['window'][1]-ck['config']['loss']['window'][0])/scale
        try:
            for i,row in enumerate(cases):
                path=cd/f"{row['case_id']}.json"
                if path.exists():
                    p=read_json(path)
                    if p['source_sha256']!=row['sha256'] or p['checkpoint_sha256']!=protocol['checkpoint_sha256']:raise ValueError('Stale profile')
                    continue
                publish('collecting',case_id=row['case_id'],completed=i,total=len(cases));cbct,prior,gt,valid=read_scan(row)
                pred=predict_volume(model,cbct,prior,ck['normalization'],tile=TILE,overlap=OVERLAP,device='cuda',amp=True)
                names,features=observable_profiles(pred,cbct,prior,scale,4);counts,bias,sse=profile_labels(pred,gt,valid,scale)
                if not counts.sum():raise ValueError('Empty mask')
                baseline=10*math.log10(peak**2/max(float(sse.sum()/counts.sum()),1e-20));oracle=10*math.log10(peak**2/max(float((sse-counts*bias*bias).sum()/counts.sum()),1e-20))
                artifact={'case_id':row['case_id'],'source_sha256':row['sha256'],'checkpoint_sha256':protocol['checkpoint_sha256'],'split':split_name,
                          'feature_names':names,'features':features.tolist(),'valid_counts':counts.tolist(),'host_bias_normalized':bias.tolist(),'host_sse_normalized':sse.tolist(),
                          'host_psnr_db':baseline,'oracle_slice_bias_psnr_db':oracle,'physical_spacing_zyx':row['metadata'].get('output_spacing_zyx_mm')}
                atomic_json(path,artifact);print(row['case_id'],baseline,oracle,flush=True);del pred,cbct,prior,gt,valid
            publish('complete',completed=len(cases),total=len(cases))
        except BaseException as e:publish('failed',error=str(e));raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--gpu',type=int,required=True)
    p.add_argument('--split',choices=['train','val'],required=True);p.add_argument('--parts',type=int,default=1);p.add_argument('--part',type=int,default=0);a=p.parse_args();collect(a.checkpoint,a.out,a.gpu,a.split,a.parts,a.part)
