"""Validate a stacked image residual above the frozen first-test MARVEL base.

Validation alone may select the new layer. Re-evaluation on the same historical
13 scans is explicitly marked as a repeat, not a new independent held-out test.
"""
from __future__ import annotations
import argparse,fcntl,json,math,os,statistics,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import h5py,numpy as np,torch
from validation.evaluate_calibrated import physical_psnr_metrics
from validation.evaluate_heart_main import submit_scores,aggregate_scan,SCORE_WORKERS
from rstar_marvel.observed_data import DATA_ROOT,PARENT_ONLY_ROOT,SCHEMA,ObservedScan,CORE,HALO
from rstar_marvel.observed_refiner import ObservedMotionRefiner
from rstar_marvel.observed_inference import ObservedEnsemble,predict_observed_volume
from rstar_marvel.observed_coarse import COARSE_SCHEMA,CoarseObservedRefiner,predict_coarse_volume
from rstar_marvel.observed_stacked import STACK_SCHEMA,StackedObservedRefiner,predict_stacked_volume
from rstar_marvel.observed_calibration import residual_moments
from scripts.cache_observed_parent import sha,atomic_json,check_provenance,_check_existing
from scripts.score_observed_coarse_combination import load_checkpoint

BASE_CACHE_SCHEMA='observed_stacked_full_validation_base_v1_no_par'

@torch.no_grad()
def load_base(selection,p,split):
    lock=selection['lock'];paths=list(map(Path,selection['checkpoints']))
    if len(paths)!=4 or [sha(x) for x in paths]!=[lock['checkpoint_sha256'],*lock['ensemble_sha256'],lock['coarse_checkpoint_sha256']] or lock['parent_sha256']!=p['checkpoint_sha256'] or lock['calibration_sha256']!=p['calibration_sha256']:raise ValueError('Invalid immutable base')
    models=[];motions=[]
    for path in paths[:3]:
        m,q=load_checkpoint(path,SCHEMA,p,split,ObservedMotionRefiner)
        if q['smoke'] or q['train_ids']!=split['train']:raise ValueError('Need full fine base')
        models.append(m);motions.append(q['motion'])
    coarse,cp=load_checkpoint(paths[3],COARSE_SCHEMA,p,split,CoarseObservedRefiner)
    if cp['smoke'] or cp['train_ids']!=split['train']:raise ValueError('Need full coarse base')
    return ObservedEnsemble(models,motions,lock['ensemble_weights']).eval(),coarse

@torch.no_grad()
def base_prediction(fine,coarse,lock,observed,spacing,progress=None):
    pred,stats=predict_observed_volume(fine,observed,spacing,core=tuple(lock['core']),halo=tuple(lock['halo']),overlap=tuple(lock['overlap']),motion=lock['motion'],target_batch=lock['target_batch'],tta_xy=lock['tta_xy'],shift_tta=lock.get('shift_tta',False),taper_blend=lock.get('taper_blend',False),progress=progress)
    pred*=.02;base=observed['parent']*.02;coarse_delta=predict_coarse_volume(coarse,observed,target_batch=lock['coarse_target_batch']);coarse_delta*=.02
    pred*=lock['residual_scale'];pred+=(1-lock['residual_scale'])*base;coarse_delta*=lock['coarse_scale'];pred+=coarse_delta
    return pred,stats

def load_cached(path,cid,shape,selection_sha):
    with h5py.File(path,'r') as f:
        if set(f)!={'base'} or f.attrs['schema']!=BASE_CACHE_SCHEMA or f.attrs['case']!=cid or f.attrs['split']!='val' or f.attrs['selection_sha256']!=selection_sha or f['base'].shape!=shape or f['base'].dtype!=np.float32:raise ValueError('Validation base cache mismatch')
        x=f['base'][:];stats=json.loads(f.attrs['stats'])
    if not np.isfinite(x).all():raise ValueError('Nonfinite base cache')
    return x,stats

def save_cached(path,cid,base,stats,selection_sha):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.partial')
    with h5py.File(tmp,'w') as f:
        f.attrs.update(schema=BASE_CACHE_SCHEMA,case=cid,split='val',selection_sha256=selection_sha,stats=json.dumps(stats))
        chunks=(1,*[min(n,c) for n,c in zip(base.shape[1:],(16,64,64))]);d=f.create_dataset('base',shape=base.shape,dtype='float32',chunks=chunks,compression='lzf')
        for t in range(len(base)):d[t]=base[t]
        f.flush()
    os.replace(tmp,path)

def main(a):
    torch.set_num_threads(4)
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    p=json.loads(a.provenance.read_text());check_provenance(p);split=json.loads((DATA_ROOT/'scan_split.json').read_text());selection=json.loads(a.selection.read_text());selection_sha=sha(a.selection);base_lock=selection['lock']
    if a.cache_only and (a.split!='val' or not a.base_cache or a.stack_checkpoint):raise ValueError('Cache only makes validation predictions')
    if a.split=='test' and (a.cache_only or a.base_cache or not a.acknowledge_repeat or not a.full_metrics or not a.locked_validation):raise ValueError('Explicit repeat test lock and full metrics required')
    if not a.cache_only and not a.stack_checkpoint:raise ValueError('Need stack checkpoint')
    if not 0<=a.stack_scale<=1.5 or a.stack_target_batch<1 or not 0<=a.part<a.parts:raise ValueError('Invalid stack settings')
    model=None;lock=None
    if not a.cache_only:
        ck=torch.load(a.stack_checkpoint,map_location='cpu',weights_only=True);op=ck['protocol']
        if op.get('schema')!=STACK_SCHEMA or op['input_contract']!=['base','parent','sparse','static','targets','coords'] or op['smoke'] or op['train_ids']!=split['train'] or op['val_ids']!=split['val'] or op['base_selection_sha256']!=selection_sha or op['base_lock']!=base_lock or op['parent_sha256']!=p['checkpoint_sha256'] or op['calibration_sha256']!=p['calibration_sha256']:raise ValueError('Ineligible stack checkpoint')
        model=StackedObservedRefiner(**op['model_options']).cuda().eval();model.load_state_dict(ck['model']);del ck
        lock=dict(schema=STACK_SCHEMA,base_selection_sha256=selection_sha,base_lock=base_lock,stack_checkpoint_sha256=sha(a.stack_checkpoint),stack_scale=a.stack_scale,stack_target_batch=a.stack_target_batch,stack_shift_tta=a.stack_shift_tta,core=list(CORE),halo=list(HALO),full_metrics=a.full_metrics,repeat_design=True)
        if a.split=='test':
            v=json.loads(a.locked_validation.read_text())
            if v['scope']!='val' or v['scans']!=6 or v['phases']!=61 or not v['complete'] or v['delta_psnr_db']<selection['validation_gain']+.20:raise ValueError('Need complete validations with >=.20 dB improvement over first locked base')
            if {k:x for k,x in lock.items() if k!='full_metrics'}!={k:x for k,x in v['lock'].items() if k!='full_metrics'}:raise ValueError('Repeat test lock mismatch')
        a.out.mkdir(parents=True,exist_ok=True);(a.out/'cases').mkdir(exist_ok=True)
        if (a.out/'protocol.json').exists():
            if json.loads((a.out/'protocol.json').read_text())!=lock:raise ValueError('Different run protocol')
        else:atomic_json(a.out/'protocol.json',lock)
    cases=split[a.split][a.part::a.parts];fine=coarse=None
    val_expected=Path(selection['validation']).parent/'cases'
    hist=Path(p['baseline_summary']).parent/'cases' if a.split=='test' else Path(p['validation_summary']).parent/'host_calibrated'/'cases'
    for cid in cases:
        st=time.monotonic();dst=a.out/'cases'/f'{cid}.json';cache_path=a.base_cache/f'{cid}.h5' if a.base_cache else None
        if not a.cache_only and dst.exists():continue
        _check_existing(a.parent_cache,cid,a.split,p);scan=ObservedScan(cid,a.split,a.parent_cache);arrays=scan.full_arrays();observed={k:arrays[k] for k in ('parent','sparse','static')}
        baseline=physical_psnr_metrics(arrays['parent']*.02,arrays['target'],arrays['valid'],.05);historic=json.loads((hist/f'{cid}.json').read_text())
        if abs(float(historic['psnr_db'])-float(baseline['psnr_db']))>.003:raise RuntimeError('Parent mismatch')
        if cache_path and cache_path.exists():base,stats=load_cached(cache_path,cid,arrays['parent'].shape,selection_sha)
        else:
            if fine is None:fine,coarse=load_base(selection,p,split)
            def base_progress(i,n):
                if i==1 or i%80==0 or i==n:print('BASE TILE',cid,i,n,round(time.monotonic()-st,1),flush=True)
            base,stats=base_prediction(fine,coarse,base_lock,observed,scan.spacing,base_progress)
        base_metrics=physical_psnr_metrics(base,arrays['target'],arrays['valid'],.05)
        if a.split=='val':
            expect=json.loads((val_expected/f'{cid}.json').read_text())['metrics']['psnr_db']
            if abs(base_metrics['psnr_db']-expect)>.003:raise RuntimeError('Frozen base reproduction differs')
        if cache_path and not cache_path.exists():save_cached(cache_path,cid,base,stats,selection_sha)
        if a.cache_only:print('BASE CACHE DONE',cid,round(time.monotonic()-st,1),flush=True);del arrays,observed,base;continue
        def progress(i,n):
            if i==1 or i%80==0 or i==n:print('STACK TILE',cid,i,n,round(time.monotonic()-st,1),flush=True)
        d,stack_stats=predict_stacked_volume(model,{**observed,'base':base/.02},target_batch=a.stack_target_batch,shift_tta=a.stack_shift_tta,progress=progress);d*=.02
        moments=residual_moments(base,base+d,arrays['target'],arrays['valid']) if a.split=='val' else None
        d*=a.stack_scale;base+=d;del d
        metrics=physical_psnr_metrics(base,arrays['target'],arrays['valid'],.05)
        if a.full_metrics:
            with ThreadPoolExecutor(max_workers=SCORE_WORKERS) as pool:metrics=aggregate_scan(submit_scores(pool,base,arrays['target'],arrays['valid'],p['protocol']['metric_config']),.05)
            if metrics['valid_voxels']!=historic['valid_voxels'] or metrics['ssim_centers']!=historic['ssim_centers']:raise ValueError('Metric support changed')
        result=dict(case_id=cid,phases=len(scan.phases),baseline=baseline,base_metrics=base_metrics,metrics=metrics,delta_psnr_db=metrics['psnr_db']-baseline['psnr_db'],stack_gain_db=metrics['psnr_db']-base_metrics['psnr_db'],motion_stats=stats,stack_stats=stack_stats,seconds=time.monotonic()-st)
        if moments is not None:result['unscaled_stack_moments']=moments
        atomic_json(dst,result);print('STACK DONE',cid,metrics['psnr_db'],'delta',result['delta_psnr_db'],'over base',result['stack_gain_db'],flush=True)
        del arrays,observed,base
    if a.cache_only:return
    r=[json.loads((a.out/'cases'/f'{c}.json').read_text()) for c in cases];m={key:statistics.mean(x['metrics'][key] for x in r) for key in ('psnr_db','mse','rmse','ssim') if key in r[0]['metrics']};delta=statistics.mean(x['delta_psnr_db'] for x in r)
    summary=dict(scope=a.split,scans=len(r),phases=sum(x['phases'] for x in r),complete=len(r)==len(split[a.split]),lock=lock,baseline_psnr_db=statistics.mean(x['baseline']['psnr_db'] for x in r),scan_equal_mean=m,delta_psnr_db=delta,per_scan_delta={x['case_id']:x['delta_psnr_db'] for x in r},target_met=len(r)==len(split[a.split]) and delta>=1.)
    atomic_json(a.out/'summary.json',summary);print(summary,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--provenance',type=Path,required=True);p.add_argument('--selection',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--parent-cache',type=Path,default=PARENT_ONLY_ROOT);p.add_argument('--base-cache',type=Path);p.add_argument('--cache-only',action='store_true');p.add_argument('--stack-checkpoint',type=Path);p.add_argument('--stack-scale',type=float,default=1.);p.add_argument('--stack-target-batch',type=int,default=4);p.add_argument('--stack-shift-tta',action='store_true');p.add_argument('--split',choices=['val','test'],default='val');p.add_argument('--locked-validation',type=Path);p.add_argument('--acknowledge-repeat',action='store_true');p.add_argument('--full-metrics',action='store_true');p.add_argument('--parts',type=int,default=1);p.add_argument('--part',type=int,default=0);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/'eval.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);(a.out/'eval.pid').write_text(str(os.getpid()));main(a)
