"""Full validation-volume axial intensity-bias diagnostic on a fixed host."""
import argparse
from datetime import datetime
import fcntl
import math
import os
from pathlib import Path
from statistics import fmean
import numpy as np
import torch
from rstar4d.data.contracts import validate_manifest,snapshot
from rstar4d.models import model_from_checkpoint
from rstar4d.inference.sliding_window import predict_volume
from rstar4d.training.checkpoint import load_checkpoint
from rstar4d.utils.io import atomic_json,read_json,sha256
from validation.evaluate_heart_main import TILE,OVERLAP,read_scan


def axial_statistics(pred,cbct,prior,target,valid,peak):
    if pred.shape!=target.shape or cbct.shape!=target.shape or valid.shape!=target.shape or prior.shape!=target.shape[1:] or target.ndim!=4:
        raise ValueError('Expected matching TZYX images and static ZYX prior')
    slices=[];total_sse=0.;total_count=0;sum_error=0.;shared_gain=0.;phase_gain=0.;affine_gain=0.;zlen=target.shape[1]
    for z in range(zlen):
        mask=np.asarray(valid[:,z],dtype=bool);n=int(mask.sum())
        if not n:continue
        p=np.asarray(pred[:,z],dtype=np.float64);g=np.asarray(target[:,z],dtype=np.float64);raw=np.asarray(cbct[:,z],dtype=np.float64);ref=np.broadcast_to(np.asarray(prior[z],dtype=np.float64),g.shape)
        e=p-g;selected=e[mask];sse=float(np.dot(selected,selected));esum=float(selected.sum());bias=esum/n;gain=esum**2/n
        phases=0.
        for i in range(g.shape[0]):
            ni=int(mask[i].sum())
            if ni:phases+=float(e[i][mask[i]].sum())**2/ni
        a=p[mask];b=g[mask];am=float(a.mean());bm=float(b.mean());x=a-am;y=b-bm;var=float(np.dot(x,x));cov=float(np.dot(x,y));tvar=float(np.dot(y,y))
        affine_sse=max(0.,tvar-cov**2/max(var,1e-20));gain_aff=max(0.,sse-affine_sse)
        total_sse+=sse;sum_error+=esum;total_count+=n;shared_gain+=gain;phase_gain+=phases;affine_gain+=gain_aff
        slices.append({'z':z,'relative_z':(z+.5)/zlen,'valid_voxels':n,'host_sse':sse,'host_mse':sse/n,'host_bias':bias,
                       'host_mean':am,'target_mean':bm,'phase_fdk_mean':float(raw[mask].mean()),'static_prior_mean':float(ref[mask].mean()),
                       'raw_bias':float((raw-g)[mask].mean()),'prior_bias':float((ref-g)[mask].mean()),'shared_bias_sse':gain,
                       'affine_slope_oracle':cov/max(var,1e-20),'affine_bias_oracle':bm-cov/max(var,1e-20)*am})
    if not total_count:raise ValueError('Empty valid volume')
    def psnr(sse,count=total_count):return 10*math.log10(peak**2/max(sse/count,1e-20))
    regions={}
    for name,lo,hi in [('first_5pct',0,.05),('next_5pct',.05,.10),('interior_80pct',.10,.90),('penultimate_5pct',.90,.95),('last_5pct',.95,1.)]:
        subset=[s for s in slices if lo<=s['relative_z']<hi];n=sum(s['valid_voxels'] for s in subset);sse=sum(s['host_sse'] for s in subset)
        if n:regions[name]={'valid_fraction':n/total_count,'error_fraction':sse/max(total_sse,1e-20),'psnr_db':psnr(sse,n),
                            'mean_bias':sum(s['host_bias']*s['valid_voxels'] for s in subset)/n,
                            'slice_bias_error_fraction':sum(s['shared_bias_sse'] for s in subset)/max(sse,1e-20)}
    return {'host_psnr_db':psnr(total_sse),'global_bias_oracle_psnr_db':psnr(max(0.,total_sse-sum_error**2/total_count)),
            'slice_bias_oracle_psnr_db':psnr(max(0.,total_sse-shared_gain)),'phase_slice_bias_oracle_psnr_db':psnr(max(0.,total_sse-phase_gain)),
            'slice_affine_oracle_psnr_db':psnr(max(0.,total_sse-affine_gain)),
            'slice_bias_error_fraction':shared_gain/max(total_sse,1e-20),'phase_slice_bias_error_fraction':phase_gain/max(total_sse,1e-20),
            'global_bias':sum_error/total_count,'valid_voxels':total_count,'host_mse':total_sse/total_count,'regions':regions,'slices':slices}


def inspect(checkpoint,out,gpu,case_ids):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=str(gpu) or not torch.cuda.is_available():raise RuntimeError('GPU visibility mismatch')
    torch.set_num_threads(4);ck=load_checkpoint(checkpoint,False);manifest=Path(ck['manifest']);split=ck['split'];rows=validate_manifest(manifest,split,verified=manifest.with_name('verified_pairs.json'))
    if ck['data_snapshot']!=snapshot(rows,split):raise ValueError('Data changed')
    val=[r for r in rows if str(r['animal_id']) in split['val']];case_ids=set(case_ids) if case_ids else {r['case_id'] for r in val}
    if not case_ids or not case_ids<={r['case_id'] for r in val}:raise ValueError('Only validation scans allowed')
    val=[r for r in val if r['case_id'] in case_ids];out.mkdir(parents=True,exist_ok=True);cd=out/'cases';cd.mkdir(exist_ok=True)
    protocol={'scope':'full validation axial diagnostic; oracle corrections use GT, not inference metrics','checkpoint_sha256':sha256(checkpoint),
              'manifest_sha256':sha256(manifest),'tile_zyx':list(TILE),'overlap_zyx':list(OVERLAP),'case_ids':[r['case_id'] for r in val]}
    with (out/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);(out/'pid').write_text(f'{os.getpid()}\n')
        if (out/'protocol.json').exists() and read_json(out/'protocol.json')!=protocol:raise ValueError('Different diagnostic protocol')
        atomic_json(out/'protocol.json',protocol);model=model_from_checkpoint(ck).cuda().eval();peak=ck['config']['loss']['window'][1]-ck['config']['loss']['window'][0];results=[]
        try:
            for i,r in enumerate(val):
                path=cd/f"{r['case_id']}.json"
                if path.exists():
                    item=read_json(path)
                    if item['source_sha256']!=r['sha256']:raise ValueError('Stale case')
                else:
                    atomic_json(out/'live.json',{'phase':'evaluating','pid':os.getpid(),'physical_gpu':gpu,'case_id':r['case_id'],'completed':i,'total':len(val),'timestamp':datetime.now().astimezone().isoformat()})
                    cbct,prior,gt,valid=read_scan(r);pred=predict_volume(model,cbct,prior,ck['normalization'],tile=TILE,overlap=OVERLAP,device='cuda',amp=True)
                    item={'case_id':r['case_id'],'source_sha256':r['sha256'],**axial_statistics(pred,cbct,prior,gt,valid,peak)};atomic_json(path,item);del cbct,prior,gt,valid,pred
                    print(r['case_id'],item['host_psnr_db'],item['slice_bias_oracle_psnr_db'],flush=True)
                results.append(item)
            keys=[k for k in results[0] if k.endswith('_psnr_db') or k.endswith('_error_fraction')]
            means={k:fmean(r[k] for r in results) for k in keys};summary={'scope':protocol['scope'],'protocol':protocol,'scans':len(results),'scan_equal_mean':means,
                'deltas_vs_host_db':{k:v-means['host_psnr_db'] for k,v in means.items() if k.endswith('_psnr_db')}};atomic_json(out/'summary.json',summary)
            atomic_json(out/'live.json',{'phase':'complete','pid':os.getpid(),'physical_gpu':gpu,'summary':str(out/'summary.json')})
        except BaseException as e:atomic_json(out/'live.json',{'phase':'failed','pid':os.getpid(),'error':str(e)});raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--gpu',type=int,required=True);p.add_argument('--case-id',action='append');a=p.parse_args();inspect(a.checkpoint,a.out,a.gpu,a.case_id)
