"""Full-volume evaluation for the original contiguous-window MARVEL adapter."""
from __future__ import annotations
import argparse,fcntl,json,os,statistics,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import torch
from validation.evaluate_calibrated import physical_psnr_metrics
from validation.evaluate_heart_main import submit_scores,aggregate_scan,SCORE_WORKERS
from rstar_marvel.observed_data import DATA_ROOT,PARENT_ONLY_ROOT,ObservedScan,CORE,HALO
from rstar_marvel.observed_time_windows import WINDOW_SCHEMA,TimeWindowPARRefiner,FullTimeWindowSource,predict_time_window_volume,stat
from rstar_marvel.observed_inference import predict_observed_volume
from rstar_marvel.observed_calibration import joint_residual_moments,multi_residual_moments
from rstar_marvel.observed_coarse import COARSE_SCHEMA,COARSE_FACTOR,CoarseObservedRefiner,predict_coarse_volume
from scripts.train_observed_time_windows import INPUT,load_base
from scripts.cache_observed_parent import sha,atomic_json,ready,replay_parent,load_frozen_parent,_check_existing,check_provenance

def main(a):
    torch.set_num_threads(4)
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    p=json.loads(a.provenance.read_text());check_provenance(p);split=json.loads((DATA_ROOT/'scan_split.json').read_text())
    ck=torch.load(a.adapter_checkpoint,map_location='cpu',weights_only=True);proto=ck['protocol']
    if proto.get('schema')!=WINDOW_SCHEMA or proto.get('partition')!='contiguous_acquisition_time_only' or proto.get('input_contract')!=INPUT or proto['smoke'] or proto['train_ids']!=split['train'] or proto['val_ids']!=split['val'] or proto['parent_sha256']!=p['checkpoint_sha256'] or proto['calibration_sha256']!=p['calibration_sha256'] or proto['core']!=list(CORE):raise ValueError('Need a complete original time-window adapter, never source-phase PAR')
    if len(set(a.base_checkpoints))!=len(a.base_checkpoints) or not 0<=a.fine_scale<=2 or not 0<=a.window_scale<=2:raise ValueError('Invalid evaluation protocol')
    independent=proto.get('base_mode')=='parent'
    if independent:
        if proto['base_checkpoints'] or proto['base_weights']!='identity_parent':raise ValueError('Invalid independent parent adapter')
        weights=a.fine_weights
    else:
        if a.fine_weights is not None:raise ValueError('Frozen adapter base weights may not be overridden')
        weights=None if proto['base_weights']=='equal' else proto['base_weights']
    base_scale=float(proto.get('base_residual_scale',1.))
    if not 0<=base_scale<=2:raise ValueError('Invalid frozen base residual scale')
    base_model,records=load_base(a.base_checkpoints,p,split,weights=weights)
    if not independent and records!=proto['base_checkpoints']:raise ValueError('Original frozen base changed')
    model=TimeWindowPARRefiner(**proto['model_options']).cuda().eval();model.load_state_dict(ck['model']);del ck
    lock=dict(schema=WINDOW_SCHEMA,partition='contiguous_acquisition_time_only',gate_metadata='observed_ECG_gate_indices',adapter_sha256=sha(a.adapter_checkpoint),base_checkpoints=records,base_weights=proto['base_weights'] if not independent else ('equal' if weights is None else list(base_model.weights)),base_residual_scale=base_scale,parent_sha256=p['checkpoint_sha256'],calibration_sha256=p['calibration_sha256'],fine_core=list(CORE),fine_halo=list(HALO),fine_overlap=[0,0,0],fine_target_batch=proto['base_target_batch'],adapter_core=list(CORE),adapter_overlap=list(a.adapter_overlap),fine_scale=a.fine_scale,window_scale=a.window_scale,amp=True,full_metrics=a.full_metrics)
    if independent:lock['adapter_base_mode']='parent'
    coarse=None
    if a.coarse_checkpoint:
        ck=torch.load(a.coarse_checkpoint,map_location='cpu',weights_only=True);op=ck['protocol']
        if op.get('schema')!=COARSE_SCHEMA or op['factor']!=COARSE_FACTOR or op['smoke'] or op['train_ids']!=split['train'] or op['val_ids']!=split['val'] or op['parent_sha256']!=p['checkpoint_sha256'] or op['calibration_sha256']!=p['calibration_sha256'] or not 0<=a.coarse_scale<=2 or a.coarse_target_batch<1:raise ValueError('Invalid observed coarse checkpoint')
        coarse=CoarseObservedRefiner(**op['model_options']).cuda().eval();coarse.load_state_dict(ck['model']);del ck
        lock.update(coarse_checkpoint_sha256=sha(a.coarse_checkpoint),coarse_schema=COARSE_SCHEMA,coarse_factor=COARSE_FACTOR,coarse_scale=a.coarse_scale,coarse_target_batch=a.coarse_target_batch)
    if a.split=='test':
        if not a.locked_validation or not a.full_metrics or a.limit:raise ValueError('Test requires complete validation lock')
        v=json.loads(a.locked_validation.read_text())
        if v['scope']!='val' or v['scans']!=6 or v['phases']!=61 or not v['complete'] or {k:x for k,x in lock.items() if k!='full_metrics'}!={k:x for k,x in v['lock'].items() if k!='full_metrics'}:raise ValueError('Validation lock differs')
        parent,norm,cal=load_frozen_parent(p,'cuda');hist=Path(p['baseline_summary']).parent/'cases'
    else:parent=norm=cal=None;hist=Path(p['validation_summary']).parent/'host_calibrated'/'cases'
    manifest={x['case_id']:x for x in json.loads((DATA_ROOT/'projection_manifest.json').read_text())}
    all_cases=split[a.split];cases=all_cases[a.part::a.parts]
    if a.limit:cases=cases[:a.limit]
    a.out.mkdir(parents=True,exist_ok=True);(a.out/'cases').mkdir(exist_ok=True)
    if (a.out/'protocol.json').exists():
        if json.loads((a.out/'protocol.json').read_text())!=lock:raise ValueError('Different protocol')
    else:atomic_json(a.out/'protocol.json',lock)
    for cid in cases:
        dst=a.out/'cases'/f'{cid}.json'
        if dst.exists():continue
        st=time.monotonic();case=DATA_ROOT/'cases'/cid
        if manifest[cid]['split']!=a.split or manifest[cid]['stat']!=stat(case/'projections.h5'):raise ValueError('Acquisition source changed')
        if not ready(a.parent_cache,cid):
            if a.split!='test':raise ValueError('Missing observed validation parent')
            replay_parent(cid,'test',a.parent_cache,p,parent,norm,cal)
        _check_existing(a.parent_cache,cid,a.split,p);scan=ObservedScan(cid,a.split,a.parent_cache);arrays=scan.full_arrays();observed={k:arrays[k] for k in ('parent','sparse','static')}
        baseline=physical_psnr_metrics(arrays['parent']*.02,arrays['target'],arrays['valid'],.05);historic=json.loads((hist/f'{cid}.json').read_text())
        if abs(float(historic['psnr_db'])-float(baseline['psnr_db']))>.003:raise ValueError('Frozen parent mismatch')
        print('START WINDOW',cid,'baseline',baseline['psnr_db'],'phases',len(scan.phases),flush=True)
        def fine_progress(i,n):
            if i==1 or i%80==0 or i==n:print('FINE TILE',cid,i,n,'seconds',round(time.monotonic()-st,1),flush=True)
        fine,stats=predict_observed_volume(base_model,observed,scan.spacing,core=CORE,halo=HALO,overlap=(0,0,0),target_batch=proto['base_target_batch'],progress=fine_progress)
        if base_scale!=1.:fine*=base_scale;fine+=(1-base_scale)*arrays['parent']
        print('ORIGINAL WINDOW PREPROCESS',cid,flush=True);source=FullTimeWindowSource(case)
        if source.phases!=scan.phases:raise ValueError('Acquisition gate phases mismatch')
        def progress(kind,i,j,n):
            if (kind=='par' and j==n) or (kind=='tile' and (j==1 or j%120==0 or j==n)):print('WINDOW',kind,cid,i,j,n,'seconds',round(time.monotonic()-st,1),flush=True)
        delta=predict_time_window_volume(model,source,observed,arrays['parent'] if independent else fine,overlap=tuple(a.adapter_overlap),progress=progress);del source
        fine*=.02;delta*=.02;parent_phys=arrays['parent']*.02
        moments=joint_residual_moments(parent_phys,fine,delta,arrays['target'],arrays['valid']) if a.split=='val' else None
        coarse_delta=None;multi=None
        if coarse is not None:
            print('COARSE INFERENCE',cid,flush=True);coarse_delta=predict_coarse_volume(coarse,observed,target_batch=a.coarse_target_batch);coarse_delta*=.02
            if a.split=='val':multi=multi_residual_moments(parent_phys,[fine-parent_phys,delta,coarse_delta],arrays['target'],arrays['valid'])
        fine_metrics=physical_psnr_metrics(fine,arrays['target'],arrays['valid'],.05)
        if a.fine_scale!=1.:fine*=a.fine_scale;fine+=(1-a.fine_scale)*parent_phys
        delta*=a.window_scale;fine+=delta;del parent_phys,delta
        if coarse_delta is not None:coarse_delta*=a.coarse_scale;fine+=coarse_delta;del coarse_delta
        metrics=physical_psnr_metrics(fine,arrays['target'],arrays['valid'],.05)
        if a.full_metrics:
            with ThreadPoolExecutor(max_workers=SCORE_WORKERS) as pool:metrics=aggregate_scan(submit_scores(pool,fine,arrays['target'],arrays['valid'],p['protocol']['metric_config']),.05)
            if metrics['valid_voxels']!=historic['valid_voxels'] or metrics['ssim_centers']!=historic['ssim_centers']:raise ValueError('ROI metric changed')
        r=dict(case_id=cid,phases=len(scan.phases),baseline=baseline,metrics=metrics,base_ensemble=fine_metrics,delta_psnr_db=metrics['psnr_db']-baseline['psnr_db'],post_base_delta=metrics['psnr_db']-fine_metrics['psnr_db'],coarse_included=coarse is not None,motion_stats=stats,seconds=time.monotonic()-st)
        if moments is not None:r['unscaled_joint_moments']=moments
        if multi is not None:r['unscaled_multi_moments']=multi
        atomic_json(dst,r);print('DONE WINDOW',cid,metrics['psnr_db'],r['delta_psnr_db'],r['post_base_delta'],flush=True);del arrays,observed,fine
    rows=[json.loads((a.out/'cases'/f'{c}.json').read_text()) for c in cases];keys=('psnr_db','mse','rmse')+ (('ssim',) if a.full_metrics else ())
    gain=statistics.mean(r['delta_psnr_db'] for r in rows);summary=dict(scope=a.split,scans=len(rows),phases=sum(r['phases'] for r in rows),complete=len(rows)==len(all_cases),lock=lock,baseline_psnr_db=statistics.mean(r['baseline']['psnr_db'] for r in rows),scan_equal_mean={k:statistics.mean(r['metrics'][k] for r in rows) for k in keys},delta_psnr_db=gain,per_scan_delta={r['case_id']:r['delta_psnr_db'] for r in rows},target_met=len(rows)==len(all_cases) and gain>=1.)
    atomic_json(a.out/'summary.json',summary);print(summary,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--provenance',type=Path,required=True);p.add_argument('--parent-cache',type=Path,default=PARENT_ONLY_ROOT);p.add_argument('--adapter-checkpoint',type=Path,required=True);p.add_argument('--base-checkpoints',type=Path,nargs='+',required=True);p.add_argument('--fine-weights',type=float,nargs='+');p.add_argument('--out',type=Path,required=True);p.add_argument('--split',choices=['val','test'],default='val');p.add_argument('--locked-validation',type=Path);p.add_argument('--full-metrics',action='store_true');p.add_argument('--fine-scale',type=float,default=1.);p.add_argument('--window-scale',type=float,default=1.);p.add_argument('--coarse-checkpoint',type=Path);p.add_argument('--coarse-scale',type=float,default=.25);p.add_argument('--coarse-target-batch',type=int,default=2);p.add_argument('--adapter-overlap',type=int,nargs=3,default=(0,0,0));p.add_argument('--limit',type=int,default=0);p.add_argument('--parts',type=int,default=1);p.add_argument('--part',type=int,default=0);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/'eval.lock').open('a') as f:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);(a.out/'eval.pid').write_text(str(os.getpid()));main(a)
