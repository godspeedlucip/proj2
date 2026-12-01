"""Direct full validation of local PIDA trained after frozen global correction.

The six saved validation maps are predictions from the final train-only
calibration (not GT). Their source, calibration and checkpoint hashes are
verified; avoiding redundant frozen-host inference makes this composition
comparison cheaper. Final test predicts its field from observable inputs.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import fcntl
import os
from pathlib import Path
from statistics import fmean
import time
import numpy as np
import torch
from rstar4d.config import load_config
from rstar4d.data.contracts import validate_manifest,snapshot
from rstar4d.models import model_from_checkpoint
from rstar4d.inference.sliding_window import predict_volume
from rstar4d.training.checkpoint import load_checkpoint
from rstar4d.utils.io import atomic_json,read_json,sha256
from validation.evaluate_heart_main import TILE,OVERLAP,METRICS,SCORE_WORKERS,read_scan,submit_scores,aggregate_scan,publish_result
from validation.evaluate_calibrated import validate_calibration,physical_psnr_metrics
from validation.calibrated_prediction import apply_correction
from validation.contextual_prediction import predict_volume_context

PROJECT=Path(__file__).resolve().parents[1];DATA=Path('/data2/liuyang/proj_2/rstar-stam-pida/data')


def load_val_map(root,entry,row,block):
    root=root.resolve();block=tuple(block);shape=tuple(row['shape'][1:])
    if entry['case_id']!=row['case_id'] or entry['split']!='val' or entry['fold'] is not None or entry['source_sha256']!=row['sha256']:raise ValueError('Expected matching validation final-train prediction map')
    f=(root/entry['map']).resolve(strict=True)
    if not f.is_relative_to(root) or sha256(f)!=entry['sha256']:raise ValueError('Validation map hash mismatch')
    with np.load(f,allow_pickle=False) as z:
        d=z['delta'].astype(np.float32)
        if tuple(z['shape_zyx'])!=shape or tuple(z['block_zyx'])!=block or str(z['source_sha256'])!=row['sha256'] or d.shape!=tuple((n+k-1)//k for n,k in zip(shape,block)) or not np.isfinite(d).all():raise ValueError('Invalid validation predicted correction geometry')
    return d,block


def evaluate(host_path,cal_path,map_manifest,local_path,out,gpu,wide,psnr_only):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=str(gpu) or not torch.cuda.is_available():raise RuntimeError('GPU visibility mismatch')
    out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4);keys=('mse','rmse','psnr_db') if psnr_only else METRICS
    def publish(phase,**fields):atomic_json(out/'live.json',{'phase':phase,'timestamp':datetime.now().astimezone().isoformat(timespec='seconds'),'pid':os.getpid(),'physical_gpu':gpu,**fields})
    with (out/'evaluate.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);(out/'evaluate.pid').write_text(f'{os.getpid()}\n')
        try:
            mf=DATA/'manifest.jsonl';sp=DATA/'scan_split.json';split=read_json(sp);rows=validate_manifest(mf,split,verified=DATA/'verified_pairs.json');data=snapshot(rows,split);cases=[r for r in rows if r['case_id'] in split['val']]
            if len(cases)!=6 or sum(r['shape'][0] for r in cases)!=61:raise ValueError('Require original full validation only')
            hh=sha256(host_path);ch=sha256(cal_path);mh=sha256(map_manifest);lh=sha256(local_path);host=load_checkpoint(host_path,False);cal=torch.load(cal_path,map_location='cpu',weights_only=True);local=load_checkpoint(local_path,False);m=read_json(map_manifest)
            if host['data_snapshot']!=data or local['data_snapshot']!=data or local['parent_checkpoint_sha256']!=hh or not local['stam']['backbone_frozen'] or not local['pida_da']['enabled'] or not all(torch.equal(x,local['state_dict'][k]) for k,x in host['state_dict'].items()) or local['config']['global_calibration']['sha256']!=mh:raise ValueError('Global residual checkpoint lineage/freeze/map mismatch')
            validate_calibration(cal,hh,sha256(mf),sha256(sp),rows,split,host['normalization']['scale'])
            if m['host_sha256']!=hh or m['calibration_sha256']!=ch or m['manifest_sha256']!=sha256(mf) or m['split_sha256']!=sha256(sp) or m['normalization_scale']!=host['normalization']['scale'] or m['train_count']!=44 or m['val_count']!=6:raise ValueError('Frozen predicted map protocol differs')
            vm={x['case_id']:x for x in m['cases'] if x['split']=='val'}
            if set(vm)!={r['case_id'] for r in cases}:raise ValueError('Validation map coverage mismatch')
            block=tuple(m['block_zyx']);maps={r['case_id']:load_val_map(map_manifest.parent,vm[r['case_id']],r,block) for r in cases}
            metric=load_config(PROJECT/'configs/metrics/pig_attenuation_v1.yaml','metrics');peak=metric['window'][1]-metric['window'][0];labels=['pida_calibrated']+(['pida_wide_calibrated'] if wide else [])
            protocol={'scope':'direct_full_validation_volumes','manifest_sha256':sha256(mf),'split_sha256':sha256(sp),'host_sha256':hh,'calibration_sha256':ch,'local_sha256':lh,'map_manifest_sha256':mh,
                'tile_zyx':list(TILE),'overlap_zyx':list(OVERLAP),'precision':'cuda_amp','metric_config':metric,'metric_names':list(keys),'wide_input_context_zyx':[16,192,192] if wide else None,'aggregation':'scan_equal','case_ids':[r['case_id'] for r in cases],'labels':labels,'calibration_training_cases':cal['protocol']['train_case_ids']}
            pp=out/'protocol.json'
            if pp.exists() and read_json(pp)!=protocol:raise ValueError('Different direct global residual protocol')
            atomic_json(pp,protocol);model=model_from_checkpoint(local).cuda().eval();todo=[]
            for label in labels:(out/label/'cases').mkdir(parents=True,exist_ok=True)
            for r in cases:
                missing=[]
                for k in labels:
                    f=out/k/'cases'/f"{r['case_id']}.json"
                    if f.exists():
                        a=read_json(f)
                        if a['source_sha256']!=r['sha256'] or a['phases']!=r['shape'][0]:raise ValueError('Stale direct result')
                    else:missing.append(k)
                if missing:todo.append((r,missing))
            with ThreadPoolExecutor(max_workers=1) as reader,ThreadPoolExecutor(max_workers=SCORE_WORKERS) as scorer:
                future=reader.submit(read_scan,todo[0][0]) if todo else None
                for i,(r,missing) in enumerate(todo):
                    publish('evaluating',case_id=r['case_id'],completed=len(cases)-len(todo)+i,total=len(cases));cbct,prior,gt,valid=future.result();future=reader.submit(read_scan,todo[i+1][0]) if i+1<len(todo) else None;delta,geometry=maps[r['case_id']]
                    for label in missing:
                        start=time.perf_counter();pred=predict_volume_context(model,cbct,prior,local['normalization'],tile=TILE,overlap=OVERLAP,context=(16,192,192),device='cuda',amp=True) if 'wide' in label else predict_volume(model,cbct,prior,local['normalization'],tile=TILE,overlap=OVERLAP,device='cuda',amp=True)
                        apply_correction(pred,delta,geometry,host['normalization']['scale'],inplace=True);result=physical_psnr_metrics(pred,gt,valid,peak) if psnr_only else aggregate_scan(submit_scores(scorer,pred,gt,valid,metric),peak)
                        publish_result(out/label,r,{**result,'seconds':time.perf_counter()-start});print(label,r['case_id'],result['psnr_db'],flush=True);del pred
                    del cbct,prior,gt,valid
            rec={k:[read_json(out/k/'cases'/f"{r['case_id']}.json") for r in cases] for k in labels};means={k:{m:fmean(float(r[m]) for r in q) for m in keys} for k,q in rec.items()}
            summary={'scope':'direct full validation, NOT test','scans':6,'phases':61,'protocol':protocol,'scan_equal_mean':means};atomic_json(out/'summary.json',summary);publish('complete',completed=6,total=6,summary=str(out/'summary.json'))
        except BaseException as e:publish('failed',error=str(e));raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--host',type=Path,required=True);p.add_argument('--calibration',type=Path,required=True);p.add_argument('--map-manifest',type=Path,required=True);p.add_argument('--local',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--gpu',type=int,required=True);p.add_argument('--wide-local',action='store_true');p.add_argument('--psnr-only',action='store_true');a=p.parse_args();evaluate(a.host,a.calibration,a.map_manifest,a.local,a.out,a.gpu,a.wide_local,a.psnr_only)
