"""Direct physical-image validation of a frozen global calibration and PIDA.

The six original validation scans, tile/overlap, normalization, data range,
validity and scan-equal aggregation match the historical test protocol. The
calibration sees only observable host/FDK/prior data, and its learned weights
are locked before inference. Optional PIDA composition uses the same field.
No held-out test inference is performed by this command.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import fcntl
import math
import os
from pathlib import Path
from statistics import fmean
import time
import torch
import numpy as np
from rstar4d.config import load_config
from rstar4d.data.contracts import validate_manifest,snapshot
from rstar4d.models import model_from_checkpoint
from rstar4d.inference.sliding_window import predict_volume
from rstar4d.training.checkpoint import load_checkpoint
from rstar4d.utils.io import atomic_json,read_json,sha256
from validation.evaluate_heart_main import TILE,OVERLAP,METRICS,SCORE_WORKERS,read_scan,submit_scores,aggregate_scan,publish_result
from validation.calibrated_prediction import correction_field,apply_correction
from validation.evaluate_validation import paired_delta
from validation.contextual_prediction import predict_volume_context
from validation.partitioned_metrics import partition_cases

PROJECT=Path(__file__).resolve().parents[1]
DATA=Path('/data2/liuyang/proj_2/rstar-stam-pida/data')


def validate_calibration(c,host_hash,manifest_hash,split_hash,rows,split,scale):
    p=c['protocol'];train={r['case_id'] for r in rows if str(r['animal_id']) in split['train']};val={r['case_id'] for r in rows if str(r['animal_id']) in split['val']};ids=p['train_case_ids'];vids=p['val_case_ids']
    if c['kind'] not in ('coarse_prior_calibration','axial_prior_calibration','hybrid_prior_calibration') or c['host_sha256']!=host_hash or p['manifest_sha256']!=manifest_hash or p['split_sha256']!=split_hash or c['normalization_scale']!=scale:raise ValueError('Calibration host/data/scale identity differs')
    if not ids or len(set(ids))!=len(ids) or len(ids)!=p['train_count'] or not set(ids)<=train:raise ValueError('Calibration training sources differ from locked train split')
    if len(vids)!=p['val_count'] or (vids and set(vids)!=val):raise ValueError('Unexpected calibration validation case identities')


def check_exact_moment_score(calibration,cid,psnr,tolerance=3e-4):
    rows=calibration['summary'].get('validation',{}).get('scans',[])
    if rows:
        expected={r['case_id']:r['corrected_psnr_db'] for r in rows}
        if cid not in expected or not math.isfinite(psnr) or abs(psnr-expected[cid])>tolerance:raise ValueError('Direct image PSNR differs from exact calibrated moment score')


def physical_psnr_metrics(pred,target,valid,peak):
    """Historical raw physical MSE/PSNR, slabwise; no SSIM for candidate screening."""
    if pred.shape!=target.shape or valid.shape!=target.shape or pred.ndim!=4 or peak<=0:raise ValueError('Invalid physical metric geometry')
    sums=[];count=0
    for lo in range(0,target.shape[1],16):
        hi=min(lo+16,target.shape[1]);m=np.asarray(valid[:,lo:hi],dtype=bool);p=np.asarray(pred[:,lo:hi],dtype=np.float64);g=np.asarray(target[:,lo:hi],dtype=np.float64)
        if not np.isfinite(p).all() or not np.isfinite(g).all():raise FloatingPointError('Nonfinite physical prediction')
        e=(p-g)[m];sums.append(float(np.dot(e,e)));count+=int(m.sum())
    if not count:raise ValueError('Empty validity mask')
    mse=math.fsum(sums)/count
    return {'valid_voxels':count,'mse':mse,'rmse':math.sqrt(mse),'psnr_db':10*math.log10(peak**2/mse) if mse else 'inf'}


def evaluate(host_path,calibration_path,out,gpu,local_path=None,wide_context=None,psnr_only=False,parts=1,part=0):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=str(gpu) or not torch.cuda.is_available():raise RuntimeError('GPU visibility mismatch')
    out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4)
    if wide_context is not None and tuple(wide_context)!=(16,192,192):raise ValueError('Expected predeclared XY192 context')
    metric_keys=('mse','rmse','psnr_db') if psnr_only else METRICS
    def publish(phase,**fields):atomic_json(out/'live.json',{'phase':phase,'timestamp':datetime.now().astimezone().isoformat(timespec='seconds'),'pid':os.getpid(),'physical_gpu':gpu,**fields})
    with (out/'evaluate.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);(out/'evaluate.pid').write_text(f'{os.getpid()}\n')
        try:
            manifest=DATA/'manifest.jsonl';sp=DATA/'scan_split.json';split=read_json(sp);rows=validate_manifest(manifest,split,verified=DATA/'verified_pairs.json');identity=snapshot(rows,split)
            cases=[r for r in rows if r['case_id'] in split['val']]
            if len(cases)!=6 or sum(r['shape'][0] for r in cases)!=61 or any(r['case_id'] in split['test'] for r in cases):raise ValueError('Require all original six full validation scans only')
            cases_all=cases;cases,partition=partition_cases(cases_all,parts,part)
            host=load_checkpoint(host_path,False);host_hash=sha256(host_path);cal=torch.load(calibration_path,map_location='cpu',weights_only=True)
            if host['data_snapshot']!=identity:raise ValueError('Host/data snapshot differs')
            validate_calibration(cal,host_hash,sha256(manifest),sha256(sp),rows,split,host['normalization']['scale'])
            local=load_checkpoint(local_path,False) if local_path else None
            if local is not None and (local['parent_checkpoint_sha256']!=host_hash or local['data_snapshot']!=identity or not local['pida_da']['enabled'] or not local['stam']['backbone_frozen'] or not all(torch.equal(v,local['state_dict'][k]) for k,v in host['state_dict'].items())):raise ValueError('Local PIDA must be an unchanged-host frozen-stage checkpoint')
            metric=load_config(PROJECT/'configs/metrics/pig_attenuation_v1.yaml','metrics');peak=metric['window'][1]-metric['window'][0]
            labels=['host','host_calibrated']+(['pida','pida_calibrated'] if local is not None else [])+(['host_wide','host_wide_calibrated'] if wide_context else [])
            protocol={'scope':'direct_full_validation_volumes','manifest_sha256':sha256(manifest),'split_sha256':sha256(sp),'host_sha256':host_hash,
                'calibration_sha256':sha256(calibration_path),'local_sha256':sha256(local_path) if local_path else None,'tile_zyx':list(TILE),'overlap_zyx':list(OVERLAP),
                'precision':'cuda_amp','metric_config':metric,'metric_names':list(metric_keys),'wide_input_context_zyx':list(wide_context) if wide_context else None,'aggregation':'scan_equal','case_ids':[r['case_id'] for r in cases_all],'labels':labels,'calibration_training_cases':cal['protocol']['train_case_ids']}
            if parts>1:protocol['partition']=partition
            pp=out/'protocol.json'
            if pp.exists() and read_json(pp)!=protocol:raise ValueError('Different direct-validation protocol')
            atomic_json(pp,protocol)
            model=model_from_checkpoint(host).cuda().eval();pida=model_from_checkpoint(local).cuda().eval() if local else None
            for label in labels:(out/label/'cases').mkdir(parents=True,exist_ok=True)
            todo=[]
            for row in cases:
                missing=[];cid=row['case_id']
                for label in labels:
                    p=out/label/'cases'/f'{cid}.json'
                    if p.exists():
                        a=read_json(p)
                        if a['source_sha256']!=row['sha256'] or a['phases']!=row['shape'][0]:raise ValueError('Stale direct-validation case result')
                    else:missing.append(label)
                if missing:todo.append((row,missing))
            with ThreadPoolExecutor(max_workers=1) as reader,ThreadPoolExecutor(max_workers=SCORE_WORKERS) as scorer:
                future=reader.submit(read_scan,todo[0][0]) if todo else None
                for index,(row,missing) in enumerate(todo):
                    publish('evaluating',case_id=row['case_id'],completed=len(cases)-len(todo)+index,total=len(cases));cbct,prior,gt,valid=future.result();future=reader.submit(read_scan,todo[index+1][0]) if index+1<len(todo) else None
                    def score(label,pred):
                        if label not in missing:return
                        start=time.perf_counter();result=physical_psnr_metrics(pred,gt,valid,peak) if psnr_only else aggregate_scan(submit_scores(scorer,pred,gt,valid,metric),peak)
                        if label=='host_calibrated':check_exact_moment_score(cal,row['case_id'],result['psnr_db'])
                        publish_result(out/label,row,{**result,'score_seconds':time.perf_counter()-start});print(label,row['case_id'],result['psnr_db'],result.get('ssim'),flush=True)
                    pred=predict_volume(model,cbct,prior,host['normalization'],tile=TILE,overlap=OVERLAP,device='cuda',amp=True)
                    delta,geom=correction_field(cal,pred,cbct,prior,device='cpu');score('host',pred)
                    if 'host_calibrated' in missing:score('host_calibrated',apply_correction(pred,delta,geom,host['normalization']['scale'],inplace=True))
                    del pred
                    if pida is not None and ('pida' in missing or 'pida_calibrated' in missing):
                        pred=predict_volume(pida,cbct,prior,local['normalization'],tile=TILE,overlap=OVERLAP,device='cuda',amp=True);score('pida',pred)
                        if 'pida_calibrated' in missing:score('pida_calibrated',apply_correction(pred,delta,geom,host['normalization']['scale'],inplace=True))
                        del pred
                    if wide_context is not None and ('host_wide' in missing or 'host_wide_calibrated' in missing):
                        pred=predict_volume_context(model,cbct,prior,host['normalization'],tile=TILE,overlap=OVERLAP,context=wide_context,device='cuda',amp=True);score('host_wide',pred)
                        if 'host_wide_calibrated' in missing:score('host_wide_calibrated',apply_correction(pred,delta,geom,host['normalization']['scale'],inplace=True))
                        del pred
                    del cbct,prior,gt,valid,delta
            records={label:{r['case_id']:read_json(out/label/'cases'/f"{r['case_id']}.json") for r in cases} for label in labels};means={label:{key:fmean(float(v[key]) for v in items.values()) for key in metric_keys} for label,items in records.items()}
            summary={'scope':'direct validation partition, NOT test' if parts>1 else 'direct full validation, NOT test','scans':len(cases),'phases':sum(r['shape'][0] for r in cases),'protocol':protocol,'scan_equal_mean':means,'paired_vs_host':{k:paired_delta(records['host'],v) for k,v in records.items() if k!='host'}}
            atomic_json(out/'summary.json',summary);publish('complete',completed=len(cases),total=len(cases),summary=str(out/'summary.json'))
        except BaseException as e:publish('failed',error=str(e));raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--host',type=Path,required=True);p.add_argument('--calibration',type=Path,required=True);p.add_argument('--local',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--gpu',type=int,required=True);p.add_argument('--wide-context',nargs=3,type=int);p.add_argument('--psnr-only',action='store_true');p.add_argument('--parts',type=int,default=1);p.add_argument('--part',type=int,default=0);a=p.parse_args();evaluate(a.host,a.calibration,a.out,a.gpu,a.local,a.wide_context,a.psnr_only,a.parts,a.part)
