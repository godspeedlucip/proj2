"""Full-grid, held-out heart_main evaluation of archived MARVEL checkpoints.

Reconstruct each test phase's real FDK/PAR contributions on the scanner grid,
stream one phase at a time, and blend overlapping motion and frozen-RSTAR tiles.
Metrics include every gt_direct valid voxel, never only the training patches.
"""
from __future__ import annotations
from dataclasses import asdict
from itertools import product
import csv
import fcntl
import json
import math
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np
import torch

from rstar4d.evaluation.image_metrics import image_metrics
from rstar4d.evaluation.report import stats
from rstar4d.inference.sliding_window import gaussian_weight

from .bridge import Grid, compose_prior
from .cache import _json
from .case import ViewTable
from .checkpoint import load_motion, restore_motion
from .heart_data import load_heart_dataset
from .host import Ablation, load_parent, predict_host, sha256
from .prepare import Calibration, ContributionPreparer, sum_error
from .tigre_fdk import TigreFDK
from .windows import ShortScan, select_windows

WINDOW=(0.,.05)
METRICS=('ssim','psnr_db','mse','rmse','mae')
DEFAULT={'motion_tile':[64,128,128],'motion_overlap':[16,32,32],
         'host_tile':[16,128,128],'host_overlap':[8,64,64],'host_amp':False}


def _read(path): return json.loads(Path(path).read_text())


def _starts(n,k,o):
    if k<1 or o<0 or o>=k: raise ValueError('Invalid evaluation tile overlap')
    if n<=k:return [0]
    starts=list(range(0,n-k+1,k-o))
    if starts[-1]!=n-k:starts.append(n-k)
    return starts


@torch.no_grad()
def dynamic_phase(adapter, raw, short_fdk, short_contrib, full_contrib, grid, calibration, *, tile, overlap):
    """Estimate motion at native resolution with overlapping 3D tiles."""
    if tuple(raw.shape)!=grid.shape or short_fdk.shape!=raw.shape or short_contrib.shape!=(12,*grid.shape) or full_contrib.shape!=short_contrib.shape:
        raise ValueError('Full-grid MARVEL arrays disagree')
    device=next(adapter.parameters()).device
    adapter.eval()
    num=np.zeros(grid.shape,dtype=np.float32); den=np.zeros_like(num)
    positions=[_starts(n,k,o) for n,k,o in zip(grid.shape,tile,overlap)]
    for origin in product(*positions):
        region=tuple(slice(a,min(a+k,n)) for a,k,n in zip(origin,tile,grid.shape))
        subgrid=grid.subgrid(region)
        local=lambda a:torch.as_tensor(np.ascontiguousarray(a),dtype=torch.float32,device=device)
        short=local(short_fdk[region]); spar=local(short_contrib[(slice(None),*region)])
        fields,_=adapter.fields(short,spar,subgrid)
        pred,support=compose_prior(local(raw[region]),local(full_contrib[(slice(None),*region)]),fields,subgrid,calibration)
        weights=gaussian_weight(subgrid.shape)*support.cpu().numpy()
        values=pred.float().cpu().numpy()
        if not np.isfinite(values).all():raise FloatingPointError('Nonfinite compensated prior tile')
        num[region]+=values*weights; den[region]+=weights
    covered=den>0
    out=np.asarray(calibration(raw),dtype=np.float32).copy()
    np.divide(num,den,out=out,where=covered)
    # At the global data boundary a pull field may leave the source FOV. Score the
    # static-prior fallback on those voxels rather than dropping them from scoring.
    return out,float(covered.mean())


def aggregate_case(rows):
    voxels=sum(r['valid_voxels'] for r in rows); centers=sum(r['ssim_centers'] for r in rows)
    if not voxels or not centers:raise ValueError('No valid test voxels or complete SSIM windows')
    mae=sum(r['mae']*r['valid_voxels'] for r in rows if r['valid_voxels'])/voxels
    mse=sum(r['rmse']**2*r['valid_voxels'] for r in rows if r['valid_voxels'])/voxels
    rmse=math.sqrt(mse);ssim=sum(r['ssim']*r['ssim_centers'] for r in rows if r['ssim_centers'])/centers
    return dict(ssim=ssim,psnr_db=20*math.log10((WINDOW[1]-WINDOW[0])/rmse) if rmse else None,
                mse=mse,rmse=rmse,mae=mae,valid_voxels=voxels,ssim_centers=centers)


def due_epochs(train_root,output,interval=10):
    result=[]
    for path in (Path(train_root)/'checkpoints').glob('epoch_*.pt'):
        n=int(path.stem.split('_')[-1])
        if n<1 or n%interval:continue
        report=Path(output)/f'epoch_{n:04d}'/'metrics.json'
        if report.exists():
            saved=_read(report)
            if saved.get('complete') is True and saved.get('epoch')==n:continue
        result.append(n)
    return sorted(set(result))


def _geometry(meta,shape,projections):
    s=meta['original_reconstruction_config']['settings'];spacing=meta['output_spacing_zyx_mm']
    grid=Grid.diagonal(shape,spacing,tuple(-(np.asarray(shape)-1)*np.asarray(spacing)/2))
    radii=[s['n_detector_cols']*s['d_detector_col_mm']*s['dso_mm']/s['dsd_mm']/2-s['fov_mask_shrink_pixels']/2*d for d in spacing[1:]]
    spec={'grid':asdict(grid),'detector_shape_vu':list(projections.shape[1:]),
          'detector_spacing_vu_mm':[s['d_detector_row_mm'],s['d_detector_col_mm']],
          'dso_mm':s['dso_mm'],'dsd_mm':s['dsd_mm'],
          'padding_vu':[s['padding_row_pixels'],s['padding_col_pixels']],'fov_radius_yx_mm':radii}
    return grid,TigreFDK.from_manifest(spec)[0]


def evaluate_scan_batch(case,adapters,parent,options):
    """Evaluate multiple checkpoints from one exact FDK/PAR preparation per scan."""
    if not adapters:raise ValueError('At least one checkpoint motion adapter is required')
    started=perf_counter();cid=case.metadata['case_id'];epochs=tuple(adapters)
    print('TEST SCAN START',cid,'epochs',epochs,flush=True)
    with h5py.File(case.row['paired_h5'],'r') as f,h5py.File(case.projection['path'],'r') as p:
        meta=json.loads(f.attrs['metadata_json']);labels=tuple(meta['phase_labels']);shape=tuple(f['prior'].shape)
        projections=p['mixed_line_integral'][:];angles=p['angles_rad'][:];view_labels=p['state_label'][:]
        s=meta['original_reconstruction_config']['settings']
        views=ViewTable(range(len(angles)),np.arange(len(angles),dtype=float),angles,view_labels,
                        time_source='simulated_uniform_view_clock_nominal_not_measured_seconds')
        windows=select_windows(views,ShortScan.centered_cone(s['n_detector_cols']*s['d_detector_col_mm'],s['dsd_mm']),labels)
        grid,backend=_geometry(meta,shape,projections)
        calibration=Calibration(tuple(meta['calibration']['coefficients']),True)
        preparer=ContributionPreparer(projections,views,grid,backend,'raw_mu')
        original=np.asarray(f['prior']);original_error=sum_error(original,calibration(preparer.full_fdk));del original
        if original_error.relative_l2>.01 and original_error.max_absolute>1e-5:
            raise ValueError(f'{cid}: Full FDK prior parity failed {original_error}')
        dynamic={ep:np.empty((len(labels),*shape),dtype=np.float32) for ep in epochs}
        coverage={ep:[] for ep in epochs}
        for i,window in enumerate(windows):
            prepared=preparer.prepare_target(window,audit=False)
            for ep,adapter in adapters.items():
                dynamic[ep][i],supported=dynamic_phase(adapter,preparer.full_fdk,prepared.short_fdk,
                    prepared.short_contributions,prepared.full_contributions,grid,calibration,
                    tile=tuple(options['motion_tile']),overlap=tuple(options['motion_overlap']))
                coverage[ep].append(supported)
                print(f'TEST MARVEL {cid} epoch={ep} phase={window.phase} coverage={supported:.5f} elapsed={perf_counter()-started:.1f}s',flush=True)
            del prepared
        del preparer,projections
        sparse=torch.from_numpy(f['cbct'][:])[None]
        target=f['target'][:]; valid=f['valid_mask'][:]
        results={}
        for ep in epochs:
            prediction=predict_host(parent,sparse,torch.from_numpy(dynamic.pop(ep))[None],tile=tuple(options['host_tile']),
                                    overlap=tuple(options['host_overlap']),amp=options['host_amp'])[0,0].numpy()
            phase_rows=[]
            for i,label in enumerate(labels):
                metrics=image_metrics(prediction[i:i+1],target[i:i+1],valid[i:i+1],window=WINDOW,win_size=11,sigma=1.5)
                rmse=metrics['rmse'];metrics.update(phase=label,mse=None if rmse is None else rmse**2,
                    psnr_db=None if not rmse else 20*math.log10((WINDOW[1]-WINDOW[0])/rmse),
                    motion_coverage=coverage[ep][i]);phase_rows.append(metrics)
                print(f'TEST METRIC {cid} epoch={ep} phase={label} SSIM={metrics["ssim"]} RMSE={rmse}',flush=True)
            del prediction
            results[ep]={'case_id':cid,'animal_id':case.metadata['animal_id'],'phase_labels':list(labels),'shape_zyx':list(shape),
                'target_sha256':case.row['paired_sha256'],'projection_stat':case.projection['stat'],
                'prior_parity':asdict(original_error),'mean_motion_coverage':float(np.mean(coverage[ep])),
                'phase_metrics':phase_rows,'seconds':perf_counter()-started,**aggregate_case(phase_rows)}
    return results


def evaluate_scan(case,adapter,parent,options):
    return evaluate_scan_batch(case,{0:adapter},parent,options)[0]


def _summary(output):
    output=Path(output)
    with (output/'summary.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        rows=[]
        for report in sorted(output.glob('epoch_*/metrics.json')):
            value=_read(report)
            if value.get('complete'):
                rows.append({'epoch':value['epoch'],'scan_count':value['scan_count'],'phase_count':value['phase_count'],
                    **{name:value['metrics'][name]['mean'] for name in METRICS}})
        tmp=output/'summary.csv.tmp'
        with tmp.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['epoch','scan_count','phase_count',*METRICS]);w.writeheader();w.writerows(rows)
        tmp.replace(output/'summary.csv')


def evaluate_checkpoints(root,epochs,device='cuda',options=None):
    """Batch queued epochs; share exact raw FDK/PAR rather than recomputing per checkpoint."""
    from .__main__ import _motion
    root=Path(root);out=root/'test_metrics';out.mkdir(exist_ok=True)
    options={**DEFAULT,**(options or {})};epochs=tuple(sorted(set(epochs)))
    if not epochs:raise ValueError('At least one archived epoch required')
    config_path=root/'configs/heart_main_gt_direct.json';config=_read(config_path)
    parent=load_parent(config['parent'],ablation=Ablation(**config['ablation']),device=device)
    split,data=load_heart_dataset(root/'data',parent,config['patch_bank'])
    jobs={}
    for epoch in epochs:
        path=root/'train'/'checkpoints'/f'epoch_{epoch:04d}.pt'
        fingerprint=sha256(path);saved=load_motion(path)
        if saved['epoch']!=epoch or saved['data_split']!=split:
            raise ValueError('Wrong archived checkpoint or test split/provenance differs')
        adapter=_motion(config['motion'],config_path.parent,device)
        restore_motion(saved,adapter,parent);adapter.eval()
        destination=out/f'epoch_{epoch:04d}';destination.mkdir(exist_ok=True)
        scans=destination/'scans';scans.mkdir(exist_ok=True)
        identity={'epoch':epoch,'checkpoint_sha256':fingerprint,'parent_sha256':parent.provenance['sha256'],
                  'metric_window':list(WINDOW),'options':options,'test_case_ids':[r['case_id'] for r in split['test']]}
        identity_file=destination/'identity.json'
        if identity_file.exists() and _read(identity_file)!=identity:raise ValueError('Evaluation checkpoint/protocol changed')
        _json(identity_file,identity)
        jobs[epoch]={'adapter':adapter,'destination':destination,'scans':scans,'identity':identity,'records':[]}
        print(f'TEST EPOCH {epoch} START {len(data["test"])} scans checkpoint={fingerprint}',flush=True)
        del saved
    for case,_,_ in data['test']:
        cid=case.metadata['case_id'];missing={};found={}
        for epoch,job in jobs.items():
            report=job['scans']/f'{cid}.json'
            if report.exists():
                cached=_read(report)
                if cached['identity']!=job['identity'] or cached['result']['phase_labels']!=case.row['phase_labels']:
                    raise ValueError('Existing scan evaluation differs from current checkpoint/test data')
                found[epoch]=cached['result']
            else:missing[epoch]=job['adapter']
        if missing:
            fresh=evaluate_scan_batch(case,missing,parent,options)
            for epoch,result in fresh.items():
                job=jobs[epoch];_json(job['scans']/f'{cid}.json',{'identity':job['identity'],'result':result})
                found[epoch]=result
        for epoch,job in jobs.items():
            result=found[epoch];records=job['records'];records.append(result)
            published=[_read(p)['result'] for p in job['scans'].glob('*.json')]
            _json(job['destination']/'status.json',{'epoch':epoch,'complete':False,'scans_completed':len(published),
                'scans_total':len(data['test']),'phases_completed':sum(len(r['phase_labels']) for r in published),'last':cid})
            print('TEST SCAN DONE',epoch,cid,{k:result[k] for k in METRICS},flush=True)
    for epoch,job in jobs.items():
        records=job['records'];phase_count=sum(len(r['phase_labels']) for r in records)
        if len(records)!=13 or phase_count!=131:raise ValueError('Complete test requires 13 scans, 131 phases')
        summary={**job['identity'],'complete':True,'split':'test','full_test_set':True,
            'scan_count':len(records),'phase_count':phase_count,'aggregation':'scan_equal',
            'metrics':{k:stats([r[k] for r in records]) for k in METRICS},'cases':records}
        _json(job['destination']/'metrics.json',summary)
        _json(job['destination']/'status.json',{'epoch':epoch,'complete':True,'scans_completed':len(records),'phases_completed':phase_count})
        print('TEST EPOCH DONE',epoch,summary['metrics'],flush=True)
    _summary(out)


def evaluate_checkpoint(root,epoch,device='cuda',options=None):
    return evaluate_checkpoints(root,[epoch],device=device,options=options)
