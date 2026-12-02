"""Complete no-PAR validation and locked historical test evaluation."""
from __future__ import annotations
import argparse,fcntl,json,math,os,statistics,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import torch
from validation.evaluate_calibrated import physical_psnr_metrics
from validation.evaluate_heart_main import submit_scores,aggregate_scan,SCORE_WORKERS
from rstar_marvel.observed_data import DATA_ROOT,PARENT_ONLY_ROOT,SCHEMA,ObservedScan,CORE,HALO
from rstar_marvel.observed_refiner import ObservedMotionRefiner
from rstar_marvel.observed_inference import predict_observed_volume,ObservedEnsemble
from rstar_marvel.observed_calibration import residual_moments,joint_residual_moments,multi_residual_moments,validate_final_repeat_selection
from rstar_marvel.observed_coarse import COARSE_SCHEMA,COARSE_FACTOR,CoarseObservedRefiner,CoarseResidualEnsemble,predict_coarse_volume
from rstar_marvel.observed_guidance import check_fine_guidance_sources
from rstar_marvel.observed_aniso import ANISO_SCHEMA,ANISO_FACTOR,predict_aniso_volume
from scripts.cache_observed_parent import sha,atomic_json,ready,replay_parent,load_frozen_parent,_check_existing,check_provenance

def main(a):
    torch.set_num_threads(4)
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    p=json.loads(a.provenance.read_text());check_provenance(p)
    split=json.loads((DATA_ROOT/'scan_split.json').read_text())
    paths=[a.checkpoint,*a.ensemble_checkpoint]
    if len(set(paths))!=len(paths):raise ValueError('Duplicate ensemble checkpoint')
    checkpoints=[]
    for path in paths:
        saved=torch.load(path,map_location='cpu',weights_only=True);proto=saved['protocol']
        if proto.get('schema')!=SCHEMA or proto.get('input_contract')!=['parent','sparse','static','spacing','targets','coords']:
            raise ValueError('Only no-PAR checkpoints allowed')
        if saved.get('stage')!='joint' or not proto.get('refine') or proto['smoke'] or proto['train_ids']!=split['train'] or proto['val_ids']!=split['val']:
            raise ValueError('Need joint full-data checkpoint')
        if proto['parent_sha256']!=p['checkpoint_sha256'] or proto['calibration_sha256']!=p['calibration_sha256']:raise ValueError('Wrong parent')
        checkpoints.append(saved)
    proto=checkpoints[0]['protocol']
    if not 0<=a.residual_scale<=2:raise ValueError('Invalid residual strength')
    lock=dict(schema=SCHEMA,checkpoint_sha256=sha(a.checkpoint),ensemble_sha256=[sha(x) for x in a.ensemble_checkpoint],parent_sha256=proto['parent_sha256'],
              calibration_sha256=proto['calibration_sha256'],motion=proto['motion'],refine=True,
              core=list(a.core),halo=list(a.halo),overlap=list(a.overlap),target_batch=a.target_batch,residual_scale=a.residual_scale,tta_xy=a.tta_xy,amp=True,full_metrics=a.full_metrics)
    if a.shift_tta:lock['shift_tta']=True
    if a.taper_blend:lock['taper_blend']=True
    if a.ensemble_weights is not None:
        if len(paths)<2 or len(a.ensemble_weights)!=len(paths) or any(not math.isfinite(x) or x<0 for x in a.ensemble_weights) or sum(a.ensemble_weights)<=0:raise ValueError('Invalid ensemble weights')
        lock['ensemble_weights']=[float(x/sum(a.ensemble_weights)) for x in a.ensemble_weights]
    coarse=None
    if a.coarse_checkpoint:
        ck=torch.load(a.coarse_checkpoint,map_location='cpu',weights_only=True);cp=ck['protocol']
        if cp.get('schema')!=COARSE_SCHEMA or cp['factor']!=COARSE_FACTOR or cp.get('input_contract')!=['parent','sparse','static','targets','coords'] or cp['smoke'] or cp['train_ids']!=split['train'] or cp['val_ids']!=split['val'] or cp['parent_sha256']!=p['checkpoint_sha256'] or cp['calibration_sha256']!=p['calibration_sha256']:
            raise ValueError('Need full-data observation-only coarse checkpoint')
        if not 0<=a.coarse_scale<=2 or a.coarse_target_batch<1:raise ValueError('Invalid coarse inference')
        coarse=CoarseObservedRefiner(**cp['model_options']).cuda().eval();coarse.load_state_dict(ck['model'])
        lock.update(coarse_checkpoint_sha256=sha(a.coarse_checkpoint),coarse_schema=COARSE_SCHEMA,coarse_factor=COARSE_FACTOR,coarse_scale=a.coarse_scale,coarse_target_batch=a.coarse_target_batch)
        del ck
    guided=[x['protocol']['coarse_guidance'] for x in checkpoints if 'coarse_guidance' in x['protocol']]
    if guided and (coarse is None or any(g['checkpoint_sha256']!=lock['coarse_checkpoint_sha256'] for g in guided)):
        raise ValueError('Guided fine checkpoints require their original frozen coarse model')
    aniso=None
    if a.aniso_ensemble_checkpoint and not a.aniso_checkpoint:raise ValueError('Anisotropic ensemble requires primary checkpoint')
    if a.aniso_ensemble_weights is not None and not a.aniso_ensemble_checkpoint:raise ValueError('Anisotropic weights require multiple checkpoints')
    if a.aniso_checkpoint:
        aniso_paths=[a.aniso_checkpoint,*a.aniso_ensemble_checkpoint]
        if len(set(aniso_paths))!=len(aniso_paths):raise ValueError('Duplicate anisotropic checkpoint')
        if not 0<=a.aniso_scale<=2:raise ValueError('Invalid anisotropic strength')
        aniso_models=[]
        for path in aniso_paths:
            ck=torch.load(path,map_location='cpu',weights_only=True);ap=ck['protocol']
            if ap.get('schema')!=ANISO_SCHEMA or ap['factor']!=list(ANISO_FACTOR) or ap['input_contract']!=['parent','sparse','static','targets','coords'] or ap['smoke'] or ap['train_ids']!=split['train'] or ap['val_ids']!=split['val'] or ap['parent_sha256']!=p['checkpoint_sha256'] or ap['calibration_sha256']!=p['calibration_sha256']:
                raise ValueError('Need full-data observation-only anisotropic checkpoint')
            if a.aniso_target_batch!=ap['targets'] or a.aniso_core_z!=ap['core_z'] or a.aniso_halo_z!=ap['halo_z']:raise ValueError('Aniso inference must match training context')
            m=CoarseObservedRefiner(**ap['model_options']).cuda().eval();m.load_state_dict(ck['model']);aniso_models.append(m);del ck
        lock.update(aniso_checkpoint_sha256=sha(a.aniso_checkpoint),aniso_schema=ANISO_SCHEMA,aniso_factor=list(ANISO_FACTOR),aniso_scale=a.aniso_scale,aniso_target_batch=a.aniso_target_batch,aniso_core_z=a.aniso_core_z,aniso_halo_z=a.aniso_halo_z)
        aniso=aniso_models[0]
        if len(aniso_models)>1:
            if a.aniso_ensemble_weights is None:raise ValueError('Explicit anisotropic ensemble weights required')
            aniso=CoarseResidualEnsemble(aniso_models,a.aniso_ensemble_weights).cuda().eval()
            lock.update(aniso_ensemble_sha256=[sha(x) for x in a.aniso_ensemble_checkpoint],aniso_ensemble_weights=list(aniso.weights))
    if any('aniso_checkpoint_sha256' in g and (lock.get('aniso_checkpoint_sha256')!=g['aniso_checkpoint_sha256'] or ('aniso_ensemble_weights' in lock and lock['aniso_ensemble_weights'][0]<=0)) for g in guided):raise ValueError('Mixed-guidance fine checkpoint requires its frozen anisotropic model as primary')
    check_fine_guidance_sources(guided,[lock['checkpoint_sha256'],*lock['ensemble_sha256']],lock.get('ensemble_weights',[1.]*len(paths)),([lock['aniso_checkpoint_sha256'],*lock.get('aniso_ensemble_sha256',[])] if aniso is not None else []),lock.get('aniso_ensemble_weights',[1.] if aniso is not None else []))
    first=None
    if a.first_selection:
        first=json.loads(a.first_selection.read_text())
        if first['lock']['parent_sha256']!=p['checkpoint_sha256'] or first['lock']['calibration_sha256']!=p['calibration_sha256']:raise ValueError('Repeat reference parent mismatch')
        lock.update(repeat_design=True,first_selection_sha256=sha(a.first_selection))
    if (guided or aniso is not None) and first is None:raise ValueError('New follow-up candidates require the immutable first-test reference')
    repeat_selection_sha=None
    if a.final_repeat_selection and (a.split!='test' or first is None or not a.acknowledge_repeat):raise ValueError('Final repeat selection requires an acknowledged historical test repeat')
    if a.split=='test':
        if a.limit or not a.locked_validation or not a.full_metrics:raise ValueError('Test requires complete validation lock and full metrics')
        v=json.loads(a.locked_validation.read_text())
        if v['scope']!='val' or v['scans']!=6 or v['phases']!=61 or not v['complete']:raise ValueError('Incomplete validation')
        if {k:x for k,x in lock.items() if k!='full_metrics'}!={k:x for k,x in v['lock'].items() if k!='full_metrics'}:
            raise ValueError('Test lock differs from selected validation protocol')
        if first is not None:
            if not a.acknowledge_repeat:raise ValueError('Historical repeat requires explicit acknowledgement')
            if a.final_repeat_selection:
                record=json.loads(a.final_repeat_selection.read_text())
                validate_final_repeat_selection(first,v,record,sha(a.first_selection),sha(a.locked_validation))
                repeat_selection_sha=sha(a.final_repeat_selection)
            elif v['delta_psnr_db']<first['validation_gain']+.20:raise ValueError('Repeat requires >=.20dB complete validation gain over first base or a separately frozen disclosed final-repeat selection')
        parent,norm,cal=load_frozen_parent(p,'cuda')
        hist=Path(p['baseline_summary']).parent/'cases'
    else:
        parent=norm=cal=None
        hist=Path(p['validation_summary']).parent/'host_calibrated'/'cases'
    all_cases=split[a.split];cases=all_cases[a.part::a.parts]
    if a.limit:cases=cases[:a.limit]
    a.out.mkdir(parents=True,exist_ok=True);(a.out/'cases').mkdir(exist_ok=True)
    if (a.out/'protocol.json').exists():
        if json.loads((a.out/'protocol.json').read_text())!=lock:raise ValueError('Different run protocol')
    else:atomic_json(a.out/'protocol.json',lock)
    models=[];motions=[]
    for ck in checkpoints:
        op=ck['protocol'];m=ObservedMotionRefiner(**op['model_options']).cuda().eval();m.load_state_dict(ck['model'])
        models.append(m);motions.append(op['motion'])
    model=models[0] if len(models)==1 else ObservedEnsemble(models,motions,a.ensemble_weights).eval()
    del checkpoints
    for cid in cases:
        dst=a.out/'cases'/f'{cid}.json'
        if dst.exists():continue
        st=time.monotonic()
        if not ready(a.parent_cache,cid):
            if a.split!='test':raise ValueError('Missing observed validation parent')
            replay_parent(cid,'test',a.parent_cache,p,parent,norm,cal)
        _check_existing(a.parent_cache,cid,a.split,p)
        scan=ObservedScan(cid,a.split,a.parent_cache);arrays=scan.full_arrays()
        baseline=physical_psnr_metrics(arrays['parent']*.02,arrays['target'],arrays['valid'],.05)
        historic=json.loads((hist/f'{cid}.json').read_text())
        if abs(float(historic['psnr_db'])-float(baseline['psnr_db']))>.003:raise RuntimeError('Parent mismatch: '+cid)
        print('START',cid,'base',baseline['psnr_db'],'T',len(scan.phases),flush=True)
        def progress(i,n):
            if i==1 or i%40==0 or i==n:print('TILE',cid,i,n,'seconds',round(time.monotonic()-st,1),flush=True)
        observed={k:arrays[k] for k in ('parent','sparse','static')}
        pred,stats=predict_observed_volume(model,observed,scan.spacing,core=tuple(a.core),halo=tuple(a.halo),
            overlap=tuple(a.overlap),motion=proto['motion'],target_batch=a.target_batch,tta_xy=a.tta_xy,shift_tta=a.shift_tta,taper_blend=a.taper_blend,progress=progress)
        pred*=.02
        base=arrays['parent']*.02
        moments=residual_moments(base,pred,arrays['target'],arrays['valid']) if a.split=='val' else None
        joint=None;multi=None;coarse_delta=None;aniso_delta=None
        if coarse is not None:
            print('COARSE INFERENCE',cid,flush=True)
            coarse_delta=predict_coarse_volume(coarse,observed,target_batch=a.coarse_target_batch);coarse_delta*=.02
            if a.split=='val':joint=joint_residual_moments(base,pred,coarse_delta,arrays['target'],arrays['valid'])
        if aniso is not None:
            print('ANISO INFERENCE',cid,flush=True)
            aniso_delta=predict_aniso_volume(aniso,observed,target_batch=a.aniso_target_batch,core_z=a.aniso_core_z,halo_z=a.aniso_halo_z);aniso_delta*=.02
            if a.split=='val':
                corrections=[pred-base,*([coarse_delta] if coarse_delta is not None else []),aniso_delta]
                multi=multi_residual_moments(base,corrections,arrays['target'],arrays['valid']);del corrections
        if a.residual_scale!=1.:
            pred*=a.residual_scale;pred+=(1-a.residual_scale)*base
        if coarse_delta is not None:
            coarse_delta*=a.coarse_scale;pred+=coarse_delta;del coarse_delta
        if aniso_delta is not None:
            aniso_delta*=a.aniso_scale;pred+=aniso_delta;del aniso_delta
        del base
        metrics=physical_psnr_metrics(pred,arrays['target'],arrays['valid'],.05)
        if a.full_metrics:
            with ThreadPoolExecutor(max_workers=SCORE_WORKERS) as pool:
                metrics=aggregate_scan(submit_scores(pool,pred,arrays['target'],arrays['valid'],p['protocol']['metric_config']),.05)
            if metrics['valid_voxels']!=historic['valid_voxels'] or metrics['ssim_centers']!=historic['ssim_centers']:
                raise ValueError('Metric support changed')
        result=dict(case_id=cid,phases=len(scan.phases),baseline=baseline,metrics=metrics,
                    delta_psnr_db=metrics['psnr_db']-baseline['psnr_db'],motion_stats=stats,seconds=time.monotonic()-st)
        if moments is not None:result['unscaled_residual_moments']=moments
        if joint is not None:result['unscaled_joint_moments']=joint
        if multi is not None:result['unscaled_multi_moments']=multi
        atomic_json(dst,result);print('DONE',cid,metrics['psnr_db'],'delta',result['delta_psnr_db'],flush=True)
        del arrays,observed,pred
    r=[json.loads((a.out/'cases'/f'{c}.json').read_text()) for c in cases]
    m={key:statistics.mean(x['metrics'][key] for x in r) for key in ('psnr_db','mse','rmse','ssim') if key in r[0]['metrics']}
    delta=statistics.mean(x['delta_psnr_db'] for x in r)
    summary=dict(scope=a.split,scans=len(r),phases=sum(x['phases'] for x in r),complete=len(r)==len(all_cases),
                 lock=lock,baseline_psnr_db=statistics.mean(x['baseline']['psnr_db'] for x in r),scan_equal_mean=m,
                 delta_psnr_db=delta,per_scan_delta={x['case_id']:x['delta_psnr_db'] for x in r},
                 target_met=len(r)==len(all_cases) and delta>=1.)
    if repeat_selection_sha is not None:summary['repeat_selection_sha256']=repeat_selection_sha
    atomic_json(a.out/'summary.json',summary);print(summary,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parent-cache',type=Path,default=PARENT_ONLY_ROOT)
    p.add_argument('--provenance',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--ensemble-checkpoint',type=Path,action='append',default=[]);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--ensemble-weights',type=float,nargs='+')
    p.add_argument('--split',choices=['val','test'],default='val');p.add_argument('--locked-validation',type=Path)
    p.add_argument('--core',type=int,nargs=3,default=CORE);p.add_argument('--halo',type=int,nargs=3,default=HALO);p.add_argument('--overlap',type=int,nargs=3,default=(0,0,0))
    p.add_argument('--target-batch',type=int,default=4);p.add_argument('--residual-scale',type=float,default=1.);p.add_argument('--tta-xy',action='store_true');p.add_argument('--full-metrics',action='store_true')
    p.add_argument('--shift-tta',action='store_true');p.add_argument('--taper-blend',action='store_true')
    p.add_argument('--coarse-checkpoint',type=Path);p.add_argument('--coarse-scale',type=float,default=1.);p.add_argument('--coarse-target-batch',type=int,default=2)
    p.add_argument('--aniso-checkpoint',type=Path);p.add_argument('--aniso-ensemble-checkpoint',type=Path,action='append',default=[]);p.add_argument('--aniso-ensemble-weights',type=float,nargs='+');p.add_argument('--aniso-scale',type=float,default=1.);p.add_argument('--aniso-target-batch',type=int,default=2);p.add_argument('--aniso-core-z',type=int,default=8);p.add_argument('--aniso-halo-z',type=int,default=4)
    p.add_argument('--first-selection',type=Path);p.add_argument('--acknowledge-repeat',action='store_true');p.add_argument('--final-repeat-selection',type=Path)
    p.add_argument('--limit',type=int,default=0);p.add_argument('--parts',type=int,default=1);p.add_argument('--part',type=int,default=0)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/'eval.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);(a.out/'eval.pid').write_text(str(os.getpid()));main(a)
