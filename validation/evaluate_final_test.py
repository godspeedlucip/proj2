"""One locked held-out test evaluation of a validation-selected reconstruction.

No test data is used for model selection. The original 13 scans/131 phases,
source hashes, physical metric, valid masks, output tile/overlap and scan-equal
aggregation are verified against the archived RSTAR+STAM evaluation. A wide
input halo, if selected on validation, is explicitly recorded as an algorithm
change while keeping output stitching and metric identical.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import fcntl
import os
from pathlib import Path
from statistics import fmean
import time
import torch
from rstar4d.config import load_config
from rstar4d.data.contracts import validate_manifest,snapshot
from rstar4d.models import model_from_checkpoint
from rstar4d.inference.sliding_window import predict_volume
from rstar4d.training.checkpoint import load_checkpoint
from rstar4d.utils.io import atomic_json,read_json,sha256
from validation.evaluate_heart_main import TILE,OVERLAP,METRICS,SCORE_WORKERS,read_scan,submit_scores,aggregate_scan,publish_result
from validation.evaluate_calibrated import validate_calibration,physical_psnr_metrics
from validation.calibrated_prediction import correction_field,apply_correction
from validation.contextual_prediction import predict_volume_context
from validation.partitioned_metrics import partition_cases,frozen_host_audit

PROJECT=Path(__file__).resolve().parents[1];DATA=Path('/data2/liuyang/proj_2/rstar-stam-pida/data');BASE=Path('/data2/liuyang/proj_2/rstar-stam/evaluation/rstar4d_test');BASE_SPLIT=Path('/data2/liuyang/proj_2/rstar-stam/data/scan_split.json')
LABELS=('host','host_calibrated','pida','pida_calibrated','host_wide','host_wide_calibrated','pida_wide_calibrated')


def validate_selection(v,label,host,cal,local,mhash,shash,val_ids,metric):
    if v['scope']!='direct full validation, NOT test' or v['scans']!=6 or v['phases']!=61 or v['protocol']['scope']!='direct_full_validation_volumes' or set(v['protocol']['case_ids'])!=set(val_ids):raise ValueError('Require completed original direct full validation selection')
    p=v['protocol']
    if (p['host_sha256'],p['calibration_sha256'],p['local_sha256'],p['manifest_sha256'],p['split_sha256'])!=(host,cal,local,mhash,shash):raise ValueError('Selected calibration/checkpoint/data artifact mismatch')
    if p['tile_zyx']!=list(TILE) or p['overlap_zyx']!=list(OVERLAP) or p['metric_config']!=metric or p['aggregation']!='scan_equal' or label not in LABELS or label not in p['labels'] or label not in v['scan_equal_mean']:raise ValueError('Selected validation inference/metric protocol mismatch')
    if label.startswith('pida') and local is None:raise ValueError('Selected PIDA requires frozen local checkpoint')
    if 'wide' in label:
        ctx=tuple(p['wide_input_context_zyx'] or [])
        if ctx!=(16,192,192):raise ValueError('Unknown wide validation context')
        return ctx
    return None


def historical_reference(cases,split,metric):
    b=read_json(BASE/'summary.json');p=b['protocol'];old=read_json(BASE_SPLIT)
    if b['scans']!=13 or b['phases']!=131 or any(set(old[k])!=set(split[k]) for k in ('train','val','test')) or p['split_sha256']!=sha256(BASE_SPLIT) or p['tile_zyx']!=list(TILE) or p['overlap_zyx']!=list(OVERLAP) or p['metric_config']!=metric or p['aggregation']!='scan_equal':raise ValueError('Historical RSTAR+STAM metric/data protocol differs')
    by={}
    for r in cases:
        x=read_json(BASE/'cases'/f"{r['case_id']}.json")
        if x['case_id']!=r['case_id'] or x['source_sha256']!=r['sha256'] or x['phases']!=r['shape'][0]:raise ValueError('Historical test source identity differs')
        by[r['case_id']]=x
    return b,by


def evaluate(host_path,cal_path,local_path,val_summary,label,out,gpu,parts=1,part=0,audit_host=False,prior_test_summary=None):
    if audit_host and not label.endswith('_calibrated'):raise ValueError('Frozen-host ablation requires a calibrated candidate')
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=str(gpu) or not torch.cuda.is_available():raise RuntimeError('GPU visibility mismatch')
    out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4)
    def publish(phase,**fields):atomic_json(out/'live.json',{'phase':phase,'timestamp':datetime.now().astimezone().isoformat(timespec='seconds'),'pid':os.getpid(),'physical_gpu':gpu,**fields})
    with (out/'evaluate.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);(out/'evaluate.pid').write_text(f'{os.getpid()}\n')
        try:
            manifest=DATA/'manifest.jsonl';sp=DATA/'scan_split.json';split=read_json(sp);rows=validate_manifest(manifest,split,verified=DATA/'verified_pairs.json');data=snapshot(rows,split);cases=[r for r in rows if r['case_id'] in split['test']];val_ids=[r['case_id'] for r in rows if r['case_id'] in split['val']]
            if len(cases)!=13 or sum(r['shape'][0] for r in cases)!=131:raise ValueError('Expected exactly historical 13 full test scans/131 phases')
            metric=load_config(PROJECT/'configs/metrics/pig_attenuation_v1.yaml','metrics');peak=metric['window'][1]-metric['window'][0];hh=sha256(host_path);ch=sha256(cal_path);lh=sha256(local_path) if local_path else None;v=read_json(val_summary)
            context=validate_selection(v,label,hh,ch,lh,sha256(manifest),sha256(sp),val_ids,metric);baseline,basecases=historical_reference(cases,split,metric);cases_all=cases;cases,partition=partition_cases(cases_all,parts,part)
            host=load_checkpoint(host_path,False);cal=torch.load(cal_path,map_location='cpu',weights_only=True);local=load_checkpoint(local_path,False) if label.startswith('pida') else None
            if host['data_snapshot']!=data:raise ValueError('Host data snapshot differs')
            validate_calibration(cal,hh,sha256(manifest),sha256(sp),rows,split,host['normalization']['scale'])
            if local is not None and (local['data_snapshot']!=data or local['parent_checkpoint_sha256']!=hh or not local['pida_da']['enabled'] or not local['stam']['backbone_frozen'] or not all(torch.equal(x,local['state_dict'][k]) for k,x in host['state_dict'].items())):raise ValueError('Local checkpoint not frozen-host PIDA')
            protocol={'scope':'locked final held-out test, validation-selected only','validation_summary_sha256':sha256(val_summary),'selected_label':label,'selected_validation_psnr_db':v['scan_equal_mean'][label]['psnr_db'],
                'host_sha256':hh,'calibration_sha256':ch,'local_sha256':lh,'manifest_sha256':sha256(manifest),'split_sha256':sha256(sp),'historical_summary_sha256':sha256(BASE/'summary.json'),
                'tile_zyx':list(TILE),'overlap_zyx':list(OVERLAP),'wide_input_context_zyx':list(context) if context else None,'precision':'cuda_amp','metric_config':metric,'aggregation':'scan_equal','test_case_ids':[r['case_id'] for r in cases_all]}
            if audit_host:protocol['audit_frozen_host_psnr']=True
            if prior_test_summary is not None:
                previous=read_json(prior_test_summary);q=previous['protocol'];keys=('manifest_sha256','split_sha256','historical_summary_sha256','tile_zyx','overlap_zyx','metric_config','aggregation','test_case_ids')
                if previous['scope']!='locked final full test' or (previous['scans'],previous['phases'])!=(13,131) or any(q[k]!=protocol[k] for k in keys):raise ValueError('Prior observed test has a different historical evaluation protocol')
                protocol['evaluation_iteration']='retest_after_prior_observed';protocol['prior_test_summary_sha256']=sha256(prior_test_summary)
            if parts>1:protocol['partition']=partition
            pp=out/'protocol.json'
            if pp.exists() and read_json(pp)!=protocol:raise ValueError('Existing final test uses different frozen selection')
            atomic_json(pp,protocol);(out/'cases').mkdir(exist_ok=True);todo=[]
            for r in cases:
                f=out/'cases'/f"{r['case_id']}.json"
                if f.exists():
                    x=read_json(f)
                    if x['source_sha256']!=r['sha256'] or x['phases']!=r['shape'][0] or (audit_host and 'frozen_host' not in x):raise ValueError('Stale final test case')
                else:todo.append(r)
            hm=model_from_checkpoint(host).cuda().eval();pm=model_from_checkpoint(local).cuda().eval() if local else None;scale=host['normalization']['scale'];corrected=label.endswith('_calibrated')
            with ThreadPoolExecutor(max_workers=1) as reader,ThreadPoolExecutor(max_workers=SCORE_WORKERS) as scorer:
                future=reader.submit(read_scan,todo[0]) if todo else None
                for i,r in enumerate(todo):
                    publish('evaluating',case_id=r['case_id'],completed=len(cases)-len(todo)+i,total=len(cases));start=time.perf_counter();cbct,prior,gt,valid=future.result();future=reader.submit(read_scan,todo[i+1]) if i+1<len(todo) else None
                    pred=None;delta=geometry=None;raw_host=None
                    if corrected or label=='host':
                        pred=predict_volume(hm,cbct,prior,host['normalization'],tile=TILE,overlap=OVERLAP,device='cuda',amp=True)
                        if audit_host:raw_host=physical_psnr_metrics(pred,gt,valid,peak)
                        if corrected:delta,geometry=correction_field(cal,pred,cbct,prior,device='cpu')
                    if label.startswith('pida'):
                        del pred;pred=predict_volume_context(pm,cbct,prior,local['normalization'],tile=TILE,overlap=OVERLAP,context=context,device='cuda',amp=True) if context else predict_volume(pm,cbct,prior,local['normalization'],tile=TILE,overlap=OVERLAP,device='cuda',amp=True)
                    elif context is not None:
                        del pred;pred=predict_volume_context(hm,cbct,prior,host['normalization'],tile=TILE,overlap=OVERLAP,context=context,device='cuda',amp=True)
                    if corrected:apply_correction(pred,delta,geometry,scale,inplace=True)
                    result=aggregate_scan(submit_scores(scorer,pred,gt,valid,metric),peak);b=basecases[r['case_id']]
                    if result['valid_voxels']!=b['valid_voxels'] or result['ssim_centers']!=b['ssim_centers']:raise ValueError('Historical valid voxel/SSIM center count differs')
                    if audit_host:
                        if raw_host['valid_voxels']!=b['valid_voxels']:raise ValueError('Frozen host valid metric support differs')
                        result['frozen_host']=raw_host
                    publish_result(out,r,{**result,'seconds':time.perf_counter()-start});print(r['case_id'],result['psnr_db'],result['ssim'],flush=True);del pred,cbct,prior,gt,valid,delta
            records=[read_json(out/'cases'/f"{r['case_id']}.json") for r in cases];mean={k:fmean(float(x[k]) for x in records) for k in METRICS};old=baseline['scan_equal_mean']['rstar_stam'];target=old['psnr_db']+3.;delta=mean['psnr_db']-old['psnr_db']
            summary={'scope':'locked final test partition' if parts>1 else 'locked final full test','scans':len(records),'phases':sum(x['phases'] for x in records),'protocol':protocol,'scan_equal_mean':mean,'historical_rstar_stam':old,'improvement_psnr_db':delta,'target_psnr_db':target,'target_met':mean['psnr_db']>=target,
                     'per_scan_delta_psnr_db':{r['case_id']:r['psnr_db']-basecases[r['case_id']]['rstar_stam']['psnr_db'] for r in records}}
            if audit_host:summary.update(frozen_host_audit({r['case_id']:r for r in records}))
            if parts>1:summary.pop('target_met')
            atomic_json(out/'summary.json',summary);publish('complete',completed=len(cases),total=len(cases),summary=str(out/'summary.json'));print(summary,flush=True)
        except BaseException as e:publish('failed',error=str(e));raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--host',type=Path,required=True);p.add_argument('--calibration',type=Path,required=True);p.add_argument('--local',type=Path);p.add_argument('--validation-summary',type=Path,required=True)
    p.add_argument('--label',choices=LABELS,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--gpu',type=int,required=True);p.add_argument('--parts',type=int,default=1);p.add_argument('--part',type=int,default=0);p.add_argument('--audit-host',action='store_true');p.add_argument('--prior-test-summary',type=Path);a=p.parse_args();evaluate(a.host,a.calibration,a.local,a.validation_summary,a.label,a.out,a.gpu,a.parts,a.part,a.audit_host,a.prior_test_summary)
