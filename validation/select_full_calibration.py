"""All-44 training-group selection of direct and hierarchical 3D calibration.

The candidate set is specified before model fitting; all model comparisons
use held-out biological groups within the historical training split. The six
validation scans are scored only after choosing one candidate. Exact voxel
error moments support comparable physical PSNR, without test inference.
"""
import argparse
from datetime import datetime
import fcntl
import os
from pathlib import Path
from statistics import fmean
import time
import numpy as np
import torch
from rstar4d.training.checkpoint import atomic_save
from rstar4d.utils.io import atomic_json,read_json,sha256
from validation.axial_calibration import load_profiles,fit_ridge,predict_calibration,group_folds
from validation.coarse_calibration import load_coarse_profiles,CoarseRidgeFitter,fit_coarse_ridge,fit_coarse_neural,predict_coarse,coarse_psnr,coarse_mse
from validation.hybrid_calibration import block_axial_profile,after_correction,_axial_grid,_check_moments,fit_hybrid,fit_hybrid_neural,predict_hybrid


def candidates(epochs=(40,80),hybrid_epochs=(40,80)):
    items=[{'name':'identity','kind':'direct','method':'identity'}]
    items.extend({'name':f'ridge_{a:g}','kind':'direct','method':'ridge','alpha':a} for a in (.001,.01,.1,1.,10.))
    items.extend({'name':f'neural_{e}','kind':'direct','method':'neural','epochs':e} for e in epochs)
    items.extend({'name':f'hybrid_ridge_{a:g}','kind':'hybrid','method':'ridge','axial_alpha':.1,'coarse_alpha':a} for a in (.01,.1,1.,10.))
    items.extend({'name':f'hybrid_neural_{e}','kind':'hybrid','method':'neural','axial_alpha':.1,'epochs':e} for e in hybrid_epochs)
    return items


class FoldFitter:
    def __init__(self,train,axial,names,device):
        self.train=train;self.axis=axial;self.names=names;self.device=device;self.direct=None;self.spatial=None;self.axial_model=None;self.residual=None
    def _hybrid_state(self):
        if self.axial_model is None:
            self.axial_model=fit_ridge(self.axis,.1);by={p.case_id:p for p in self.axis}
            self.residual=[after_correction(p,_axial_grid(self.axial_model,by[p.case_id].features,p.bias.shape)) for p in self.train]
        return self.axial_model,self.residual
    def fit(self,spec):
        if spec['kind']=='direct':
            if spec['method']=='identity':return {'method':'identity'}
            if spec['method']=='ridge':
                if self.direct is None:self.direct=CoarseRidgeFitter(self.train)
                return self.direct.fit(spec['alpha'])
            return fit_coarse_neural(self.train,self.names,epochs=spec['epochs'],device=self.device)
        ax,residual=self._hybrid_state()
        if spec['method']=='ridge':
            if self.spatial is None:self.spatial=CoarseRidgeFitter(residual)
            model=self.spatial.fit(spec['coarse_alpha'])
        else:model=fit_coarse_neural(residual,self.names,epochs=spec['epochs'],device=self.device)
        return {'method':'hybrid','axial':ax,'spatial':model,'axial_alpha':.1,'coarse_alpha':spec.get('coarse_alpha')}


def score(spec,model,items,axis,device='cpu'):
    by={p.case_id:p for p in axis};rows=[]
    for p in items:
        delta=predict_coarse(model,p.features,device) if spec['kind']=='direct' else predict_hybrid(model,by[p.case_id].features,p.features,device)
        base=coarse_psnr(p,np.zeros_like(delta));actual=coarse_psnr(p,delta)
        rows.append({'case_id':p.case_id,'biological_group':p.group,'host_psnr_db':base,'corrected_psnr_db':actual,'delta_psnr_db':actual-base,
                     'block_bias_oracle_psnr_db':coarse_psnr(p,-p.bias),'correction_rms_normalized':float(np.sqrt(np.mean(delta**2))),'corrected_mse_normalized':coarse_mse(p,delta)})
    return {'scans':rows,'scan_equal_mean':{k:fmean(r[k] for r in rows) for k in ('host_psnr_db','corrected_psnr_db','delta_psnr_db','block_bias_oracle_psnr_db')}}


def run(axial_root,coarse_roots,out,manifest,split,device,gpu,epochs,hybrid_epochs,resume):
    if device=='cuda' and (gpu is None or os.environ.get('CUDA_VISIBLE_DEVICES')!=str(gpu) or not torch.cuda.is_available()):raise RuntimeError('GPU visibility mismatch')
    torch.set_num_threads(2);atr,ava,anames,ahost,_=load_profiles(axial_root,manifest,split,False);tr,va,names,block,host=load_coarse_profiles(coarse_roots,manifest,split,44)
    if len(tr)!=len(atr)!=44 or len(tr)!=44 or len(atr)!=44 or ahost!=host:raise ValueError('Require identical all44 training axial/coarse profiles')
    atr=[block_axial_profile(p,block[0]) for p in atr];ava=[block_axial_profile(p,block[0]) for p in ava];_check_moments(atr,tr);_check_moments(ava,va)
    folds=group_folds(tr,min(5,len({p.group for p in tr})));specs=candidates(epochs,hybrid_epochs);out.mkdir(parents=True,exist_ok=True)
    protocol={'scope':'all44 train biological-group CV selection; all6 complete validation only; no test','host_sha256':host,'manifest_sha256':sha256(manifest),'split_sha256':sha256(split),
              'feature_names':names,'axial_feature_names':anames,'block_zyx':list(block),'train_count':44,'val_count':6,'train_case_ids':[p.case_id for p in tr],'coarse_train_case_ids':[p.case_id for p in tr],
              'val_case_ids':[p.case_id for p in va],'candidates':specs,'device':device,'script_sha256':sha256(Path(__file__)),
              'folds':[{'train':[p.case_id for p in a],'held_out':[p.case_id for p in b],'held_out_groups':sorted({p.group for p in b})} for a,b in folds]}
    with (out/'workflow.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);(out/'pid').write_text(f'{os.getpid()}\n');pp=out/'protocol.json';progress=out/'cross_validation_progress.json'
        if (out/'calibration.pt').exists():raise FileExistsError('Calibration already complete')
        if pp.exists() and (not resume or read_json(pp)!=protocol):raise ValueError('Existing selection requires matching explicit resume')
        atomic_json(pp,protocol)
        cv={s['name']:[] for s in specs};startfold=0
        if resume and progress.exists():
            prior=read_json(progress);startfold=prior['completed_folds'];cv=prior['rows']
        def publish(phase,**fields):atomic_json(out/'live.json',{'phase':phase,'timestamp':datetime.now().astimezone().isoformat(timespec='seconds'),'pid':os.getpid(),'physical_gpu':gpu,**fields})
        try:
            for i,(a,b) in enumerate(folds):
                if i<startfold:continue
                held={p.group for p in b};axis=[p for p in atr if p.group not in held];fitter=FoldFitter(a,axis,names,device)
                for spec in specs:
                    publish('cv',fold=i+1,total_folds=len(folds),candidate=spec['name']);start=time.perf_counter();m=fitter.fit(spec);r=score(spec,m,b,atr,device);cv[spec['name']].extend(r['scans']);print('fold',i+1,spec['name'],r['scan_equal_mean']['delta_psnr_db'],'seconds',time.perf_counter()-start,flush=True);del m
                del fitter
                atomic_json(progress,{'completed_folds':i+1,'total_folds':len(folds),'rows':cv})
            scores={n:fmean(r['delta_psnr_db'] for r in v) for n,v in cv.items()};winner=max(specs,key=lambda s:scores[s['name']]);atomic_json(out/'cross_validation.json',{'scores':scores,'rows':cv});print('train CV',scores,'winner',winner,flush=True)
            publish('fit_final',candidate=winner['name']);m=FoldFitter(tr,atr,names,device).fit(winner);result=score(winner,m,va,ava,device)
            summary={'selected_by_train_group_cv':winner['name'],'train_cv_delta_psnr_db':scores[winner['name']],'train_count':44,'coarse_train_count':44,'val_count':6,'validation':result}
            kind='coarse_prior_calibration' if winner['kind']=='direct' else 'hybrid_prior_calibration'
            atomic_save(out/'calibration.pt',{'kind':kind,'host_sha256':host,'feature_names':names,'axial_feature_names':anames,'block_zyx':list(block),'normalization_scale':.02,'model':m,'protocol':protocol,'summary':summary});atomic_json(out/'validation_results.json',summary);publish('complete',selected=winner['name']);print(summary,flush=True)
        except BaseException as e:publish('failed',error=str(e));raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--axial-profiles',type=Path,required=True);p.add_argument('--coarse-profiles',type=Path,nargs='+',required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--manifest',type=Path,default=Path('/data2/liuyang/proj_2/rstar-stam-pida/data/manifest.jsonl'));p.add_argument('--split',type=Path,default=Path('/data2/liuyang/proj_2/rstar-stam-pida/data/scan_split.json'))
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda');p.add_argument('--gpu',type=int);p.add_argument('--neural-epochs',type=int,nargs='+',default=[40,80]);p.add_argument('--hybrid-epochs',type=int,nargs='+',default=[40,80]);p.add_argument('--resume',action='store_true');a=p.parse_args();run(a.axial_profiles,a.coarse_profiles,a.out,a.manifest,a.split,a.device,a.gpu,a.neural_epochs,a.hybrid_epochs,a.resume)
