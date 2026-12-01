"""Matched full-volume paired validation/test. Test requires locked val selection."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import statistics
import time
import numpy as np
import torch
from validation.evaluate_calibrated import physical_psnr_metrics
from validation.evaluate_heart_main import submit_scores,aggregate_scan,SCORE_WORKERS
from rstar_marvel.phase_data_v2 import DATA_ROOT,CACHE_ROOT,PhaseScan,cache_ready,CORE,HALO
from rstar_marvel.phase_refiner import PhaseRefiner
from rstar_marvel.phase_inference_v2 import predict_volume_v2
from scripts.cache_latest_parent_v2 import load_frozen,cache_case,sha,atomic_json

def main(a):
    if a.split=='test':
        raise ValueError('Real-PAR candidates are diagnostic only; use evaluate_observed_refiner.py for final test.')
    torch.set_num_threads(4)
    assert torch.cuda.is_available()
    provenance=json.loads(a.provenance.read_text())
    split=json.loads((DATA_ROOT/'scan_split.json').read_text())
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    proto=saved['protocol']
    if saved.get('stage')!='joint' or not proto.get('refine'):
        raise ValueError('Final evaluation requires the joint reconstruction checkpoint, not prior-only warmup')
    if proto['smoke'] or proto['train_ids']!=split['train'] or proto['val_ids']!=split['val']:
        raise ValueError('Full evaluation requires a formally trained checkpoint using all original train/val scans')
    if proto['parent_sha256']!=provenance['checkpoint_sha256'] or proto['calibration_sha256']!=provenance['calibration_sha256']:
        raise ValueError('Different frozen parent')
    lock={'checkpoint_sha256':sha(a.checkpoint),'parent_sha256':proto['parent_sha256'],
          'calibration_sha256':proto['calibration_sha256'],'motion':proto['motion'],'refine':proto['refine'],
          'core':list(a.core),'halo':list(a.halo),'overlap':list(a.overlap),'amp':True,'full_metrics':a.full_metrics}
    if a.split=='test':
        if a.limit or not a.locked_validation or not a.full_metrics:
            raise ValueError('Test requires full metrics, complete test set and locked validation selection')
        validation=json.loads(a.locked_validation.read_text())
        if validation['scope']!='val' or validation['scans']!=6 or validation['phases']!=61 or not validation['complete']:
            raise ValueError('Validation lock must cover full six scans')
        for key in lock:
            if key=='full_metrics':continue
            if validation['lock'][key]!=lock[key]:raise ValueError(f'Test protocol differs: {key}')
        parent,norm,cal,_=load_frozen(provenance,'cuda')
        baseline_dir=Path(provenance['baseline_summary']).parent/'cases'
    else:
        parent=norm=cal=None
        baseline_dir=Path(provenance['validation_summary']).parent/'host_calibrated'/'cases'
    cid_all=split[a.split];cases=cid_all[a.part::a.parts]
    if a.limit:cases=cases[:a.limit]
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'cases').mkdir(exist_ok=True)
    if (a.out/'protocol.json').exists():
        if json.loads((a.out/'protocol.json').read_text())!=lock:raise ValueError('Evaluation protocol differs from stored run')
    else:atomic_json(a.out/'protocol.json',lock)
    model=PhaseRefiner(**proto['model_options']).cuda().eval()
    model.load_state_dict(saved['model'])
    for cid in cases:
        path=a.out/'cases'/f'{cid}.json'
        if path.exists():continue
        start=time.monotonic()
        if not cache_ready(a.cache,cid):
            if a.split!='test':raise ValueError(f'Missing validation cache {cid}')
            cache_case(cid,'test',a.cache,provenance,parent,norm,cal)
        scan=PhaseScan(cid,a.split,a.cache)
        arrays=scan.full_arrays()
        # Baseline and new prediction use all original valid voxels, same physical scale.
        baseline=physical_psnr_metrics(arrays['parent']*.02,arrays['target'],arrays['valid'],.05)
        historic=json.loads((baseline_dir/f'{cid}.json').read_text())
        if abs(float(historic['psnr_db'])-float(baseline['psnr_db']))>.003:
            raise RuntimeError(f'Parent differs from matched baseline: {cid} {baseline["psnr_db"]} vs {historic["psnr_db"]}')
        print('START',cid,'base',baseline['psnr_db'],'T',len(scan.phases),flush=True)
        def progress(i,n):
            if i==1 or i%40==0 or i==n:print('TILE',cid,i,n,'seconds',round(time.monotonic()-start,1),flush=True)
        observed={name:arrays[name] for name in ('parent','sparse','static','raw','parts')}
        normalized,stats=predict_volume_v2(model,observed,scan.fractions,scan.spacing,scan.coeffs,
            core=tuple(a.core),halo=tuple(a.halo),overlap=tuple(a.overlap),
            device='cuda',amp=True,motion=proto['motion'],refine=proto['refine'],progress=progress)
        prediction=normalized*.02
        metrics=physical_psnr_metrics(prediction,arrays['target'],arrays['valid'],.05)
        if a.full_metrics:
            with ThreadPoolExecutor(max_workers=SCORE_WORKERS) as pool:
                metrics=aggregate_scan(submit_scores(pool,prediction,arrays['target'],arrays['valid'],provenance['protocol']['metric_config']),.05)
            if metrics['valid_voxels']!=historic['valid_voxels'] or metrics['ssim_centers']!=historic['ssim_centers']:
                raise ValueError('Evaluation mask or SSIM support drift')
        result={'case_id':cid,'phases':len(scan.phases),'baseline':baseline,'metrics':metrics,
                'delta_psnr_db':metrics['psnr_db']-baseline['psnr_db'],'motion_stats':stats,'seconds':time.monotonic()-start}
        atomic_json(path,result)
        print('DONE',cid,metrics['psnr_db'],'delta',result['delta_psnr_db'],flush=True)
        del arrays,observed,normalized,prediction
    results=[json.loads((a.out/'cases'/f'{cid}.json').read_text()) for cid in cases]
    mean=lambda name:statistics.mean(r['metrics'][name] for r in results)
    metrics={k:mean(k) for k in ('psnr_db','mse','rmse','ssim') if k in results[0]['metrics']}
    summary={'scope':a.split,'scans':len(results),'phases':sum(r['phases'] for r in results),'complete':len(results)==len(cid_all),
             'lock':lock,'baseline_psnr_db':statistics.mean(r['baseline']['psnr_db'] for r in results),
             'scan_equal_mean':metrics,'delta_psnr_db':statistics.mean(r['delta_psnr_db'] for r in results),
             'per_scan_delta':{r['case_id']:r['delta_psnr_db'] for r in results},
             'target_met':len(results)==len(cid_all) and statistics.mean(r['delta_psnr_db'] for r in results)>=1.}
    atomic_json(a.out/'summary.json',summary)
    print(summary,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,default=CACHE_ROOT);p.add_argument('--provenance',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--split',choices=['val','test'],default='val');p.add_argument('--locked-validation',type=Path)
    p.add_argument('--core',type=int,nargs=3,default=CORE);p.add_argument('--halo',type=int,nargs=3,default=HALO)
    p.add_argument('--overlap',type=int,nargs=3,default=(0,0,0));p.add_argument('--full-metrics',action='store_true')
    p.add_argument('--limit',type=int,default=0);p.add_argument('--parts',type=int,default=1);p.add_argument('--part',type=int,default=0)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/'eval.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        (a.out/'eval.pid').write_text(str(os.getpid()))
        main(a)
