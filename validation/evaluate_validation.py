"""Full-volume, paired validation comparison using the historical test protocol.

Only six validation scans are inferred, never held-out test scans. Multiple
fixed checkpoints share each scan read, and per-case results are resumable.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import fcntl
import os
import math
from pathlib import Path
import re
from statistics import fmean
import time

import numpy as np
import torch

from rstar4d.config import load_config
from rstar4d.data.contracts import snapshot,validate_manifest
from rstar4d.inference.sliding_window import predict_volume
from rstar4d.models import model_from_checkpoint
from rstar4d.training.checkpoint import load_checkpoint
from rstar4d.utils.io import atomic_json,read_json,sha256
from validation.evaluate_heart_main import TILE,OVERLAP,METRICS,SCORE_WORKERS,read_scan,submit_scores,aggregate_scan,publish_result

PROJECT=Path(__file__).resolve().parents[1]
DATA=Path('/data2/liuyang/proj_2/rstar-stam-pida/data')
PARENT_HASH='c72fe9a23c56819353248ccdf0aee2865b4746ff6d7c33ef7f0510eb671b2d93'


def parse_spec(spec):
    label,sep,path=spec.partition('=')
    if not sep or not path or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*',label):
        raise ValueError('Use unique label=checkpoint pairs')
    return label,Path(path)


def paired_delta(baseline,candidate):
    if not baseline or set(baseline)!=set(candidate): raise ValueError('Validation case identities differ')
    out={}
    for key in sorted(baseline):
        a,b=baseline[key],candidate[key]
        if any(a[k]!=b[k] for k in ('source_sha256','phases')): raise ValueError('Case data differs')
        out[key]=float(b['psnr_db'])-float(a['psnr_db'])
    return {'scan_equal_delta_psnr_db':fmean(out.values()),'per_scan_delta_psnr_db':out}


def assert_reusable_baseline(a,b):
    keys=('scope','split_sha256','manifest_sha256','tile_zyx','overlap_zyx','precision',
          'metric_config','psnr_data_range_mm_inverse','aggregation','case_ids')
    if any(k not in a or k not in b or a[k]!=b[k] for k in keys):
        raise ValueError('Cannot reuse baseline under differing evaluation protocol')
    if a['scope']!='full_validation_volumes' or a.get('checkpoints',{}).get('stam',{}).get('sha256')!=b.get('checkpoints',{}).get('stam',{}).get('sha256'):
        raise ValueError('Cannot reuse a different baseline checkpoint or scope')


def matching_reusable_labels(previous,current):
    assert_reusable_baseline(previous,current)
    a=previous['checkpoints'];b=current['checkpoints']
    return sorted(label for label in a.keys()&b.keys() if a[label].get('sha256')==b[label].get('sha256') and a[label].get('epoch')==b[label].get('epoch'))


def input_psnr(cbct,prior,target,valid,peak):
    # Raw physical attenuation, same mask and peak as model PSNR. Z slabs
    # bound CPU temporary arrays and broadcast the static prior across T.
    if cbct.shape!=target.shape or valid.shape!=target.shape or prior.shape!=target.shape[1:]:
        raise ValueError('Raw input shapes differ')
    sums=[0.,0.];count=0
    for lo in range(0,target.shape[1],16):
        hi=min(lo+16,target.shape[1]);mask=valid[:,lo:hi].astype(bool,copy=False)
        gt=target[:,lo:hi];count+=int(mask.sum())
        for i,pred in enumerate((cbct[:,lo:hi],prior[None,lo:hi])):
            error=(pred-gt)[mask].astype(np.float64,copy=False)
            sums[i]+=float(np.dot(error,error))
    if not count:raise ValueError('No valid voxels')
    return {name:10*math.log10(peak**2/max(sse/count,1e-20)) for name,sse in zip(('phase_fdk_psnr_db','static_prior_psnr_db'),sums)}


def evaluate(checkpoints,out,gpu,reuse_baseline=None):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=str(gpu) or not torch.cuda.is_available(): raise RuntimeError('GPU visibility mismatch')
    if 'stam' not in checkpoints or sha256(checkpoints['stam'])!=PARENT_HASH:
        raise ValueError('stam must be the original historical baseline checkpoint')
    out.mkdir(parents=True,exist_ok=True)
    def publish(phase,**fields):
        atomic_json(out/'live.json',{'phase':phase,'timestamp':datetime.now().astimezone().isoformat(timespec='seconds'),
            'pid':os.getpid(),'physical_gpu':gpu,**fields})
    with (out/'evaluate.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            (out/'evaluate.pid').write_text(f'{os.getpid()}\n')
            split_path=DATA/'scan_split.json';split=read_json(split_path);manifest=DATA/'manifest.jsonl'
            rows=validate_manifest(manifest,split,verified=DATA/'verified_pairs.json');identity=snapshot(rows,split)
            cases=[row for row in rows if row['case_id'] in split['val']]
            if len(cases)!=6 or sum(row['shape'][0] for row in cases)!=61 or any(row['case_id'] in split['test'] for row in cases):
                raise ValueError('Expected exactly original 6 validation scans / 61 phases')
            metric=load_config(PROJECT/'configs/metrics/pig_attenuation_v1.yaml','metrics');peak=metric['window'][1]-metric['window'][0]
            protocol={'scope':'full_validation_volumes','split_sha256':sha256(split_path),'manifest_sha256':sha256(manifest),
                'tile_zyx':list(TILE),'overlap_zyx':list(OVERLAP),'precision':'cuda_amp','metric_config':metric,
                'psnr_data_range_mm_inverse':peak,'aggregation':'scan_equal','case_ids':[row['case_id'] for row in cases],
                'checkpoints':{}}
            saved_models={}
            for label,path in checkpoints.items():
                path=path.resolve(strict=True);saved=load_checkpoint(path,False)
                if saved['data_snapshot']!=identity:raise ValueError(f'Different data or split in {label}')
                protocol['checkpoints'][label]={'path':str(path),'sha256':sha256(path),'epoch':saved['completed_epoch']}
                saved_models[label]=saved
            pp=out/'protocol.json'
            if pp.exists() and read_json(pp)!=protocol:raise ValueError('Existing results use different checkpoints or protocol')
            atomic_json(pp,protocol)
            torch.set_num_threads(4);models={label:model_from_checkpoint(saved).cuda().eval() for label,saved in saved_models.items()}
            raw_dir=out/'raw_inputs';raw_dir.mkdir(exist_ok=True)
            if reuse_baseline is not None:
                source=reuse_baseline.resolve(strict=True);summary=read_json(source/'summary.json');previous=read_json(source/'protocol.json')
                if summary['scope']!='full validation, NOT test' or summary['scans']!=6 or summary['phases']!=61 or summary['protocol']!=previous:
                    raise ValueError('Incomplete reusable baseline summary')
                reused_labels=matching_reusable_labels(previous,protocol)
                for row in cases:
                    cid=row['case_id']
                    for relative in [Path(label)/'cases'/f'{cid}.json' for label in reused_labels]+[Path('raw_inputs')/f'{cid}.json']:
                        data=read_json(source/relative)
                        if data['source_sha256']!=row['sha256'] or data['phases']!=row['shape'][0]:raise ValueError('Different source case in reusable baseline')
                        dst=out/relative;dst.parent.mkdir(parents=True,exist_ok=True)
                        if dst.exists() and read_json(dst)!=data:raise ValueError('Existing reusable baseline result differs')
                        if not dst.exists():atomic_json(dst,data)
            todo=[]
            for row in cases:
                cid=row['case_id'];labels=[]
                for label in checkpoints:
                    dst=out/label/'cases';dst.mkdir(parents=True,exist_ok=True);result=dst/f'{cid}.json'
                    if result.exists():
                        r=read_json(result)
                        if r['source_sha256']!=row['sha256'] or r['phases']!=row['shape'][0]:raise ValueError('Stale case results')
                    else:labels.append(label)
                raw=raw_dir/f'{cid}.json'
                if raw.exists() and read_json(raw)['source_sha256']!=row['sha256']:raise ValueError('Stale raw input metrics')
                if labels or not raw.exists():todo.append((row,labels))
            with ThreadPoolExecutor(max_workers=1) as reader,ThreadPoolExecutor(max_workers=SCORE_WORKERS) as scorer:
                future=reader.submit(read_scan,todo[0][0]) if todo else None
                for index,(row,labels) in enumerate(todo):
                    cbct,prior,target,valid=future.result();future=reader.submit(read_scan,todo[index+1][0]) if index+1<len(todo) else None
                    raw=raw_dir/f"{row['case_id']}.json"
                    if not raw.exists():
                        atomic_json(raw,{'source_sha256':row['sha256'],'phases':row['shape'][0],**input_psnr(cbct,prior,target,valid,peak)})
                    for label in labels:
                        publish('evaluating',case_id=row['case_id'],model=label,completed_cases=index,total_pending_cases=len(todo))
                        start=time.perf_counter();pred=predict_volume(models[label],cbct,prior,saved_models[label]['normalization'],
                            tile=TILE,overlap=OVERLAP,device='cuda',amp=True)
                        result=aggregate_scan(submit_scores(scorer,pred,target,valid,metric),peak);del pred
                        publish_result(out/label,row,{**result,'seconds':time.perf_counter()-start})
                        print(label,row['case_id'],result['psnr_db'],flush=True)
                    del cbct,prior,target,valid
            records={label:{row['case_id']:read_json(out/label/'cases'/f"{row['case_id']}.json") for row in cases} for label in checkpoints}
            means={label:{metric:fmean(float(r[metric]) for r in result.values()) for metric in METRICS} for label,result in records.items()}
            raw=[read_json(raw_dir/f"{row['case_id']}.json") for row in cases]
            raw_means={k:fmean(r[k] for r in raw) for k in ('phase_fdk_psnr_db','static_prior_psnr_db')}
            summary={'scope':'full validation, NOT test','scans':6,'phases':61,'protocol':protocol,'raw_input_scan_equal_psnr_db':raw_means,
                'scan_equal_mean':means,'paired_vs_stam':{label:paired_delta(records['stam'],r) for label,r in records.items() if label!='stam'}}
            if 'v2_host13' in records:
                summary['paired_vs_host13']={label:paired_delta(records['v2_host13'],r) for label,r in records.items() if label!='v2_host13'}
            if reuse_baseline is not None:
                summary['baseline_reused_from']=str(reuse_baseline.resolve());summary['reused_checkpoint_labels']=reused_labels
            atomic_json(out/'summary.json',summary);publish('complete',summary=str(out/'summary.json'))
        except BaseException as exc:publish('failed',error=str(exc));raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--checkpoint',action='append',required=True)
    parser.add_argument('--out',type=Path,required=True);parser.add_argument('--gpu',type=int,required=True);parser.add_argument('--reuse-baseline',type=Path);a=parser.parse_args()
    pairs=[parse_spec(spec) for spec in a.checkpoint];checkpoints=dict(pairs)
    if len(checkpoints)!=len(pairs):parser.error('Checkpoint labels must be unique')
    evaluate(checkpoints,a.out,a.gpu,a.reuse_baseline)
