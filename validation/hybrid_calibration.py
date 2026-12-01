"""Separate global axial attenuation error from local shared spatial error.

The first regression sees full-scan axial observable quantiles/context; a
second coarse spatial regression learns the remaining phase-shared residual.
All fields are constant on the same coarse Z/Y/X blocks, so the combined
PSNR is exactly calculable from independent training/validation moments.
No GT or validity is used to construct inference features.
"""
import argparse
from pathlib import Path
from statistics import fmean
import numpy as np
import torch
from rstar4d.training.checkpoint import atomic_save
from rstar4d.utils.io import atomic_json,sha256
from validation.axial_calibration import Profile,load_profiles,fit_ridge,predict_calibration,group_folds
from validation.coarse_calibration import CoarseProfile,CoarseRidgeFitter,fit_coarse_ridge,fit_coarse_neural,load_coarse_profiles,predict_coarse,coarse_psnr,coarse_mse


def block_reduce_features(features,depth):
    x=np.asarray(features,dtype=np.float64)
    if x.ndim!=2 or len(x)<1 or depth<1 or not np.isfinite(x).all():raise ValueError('Invalid axial features')
    return np.stack([x[i:i+depth].mean(0) for i in range(0,len(x),depth)])


def block_axial_profile(p,depth):
    x=block_reduce_features(p.features,depth);starts=np.arange(0,len(p.counts),depth);n=np.add.reduceat(p.counts,starts);s=np.add.reduceat(p.sse,starts);b=np.add.reduceat(p.counts*p.bias,starts)/np.maximum(n,1)
    return Profile(p.case_id,p.group,x,n,b,s)


def after_correction(p,delta):
    d=np.asarray(delta,dtype=np.float64)
    if d.shape!=p.bias.shape or not np.isfinite(d).all():raise ValueError('Invalid residual correction shape')
    b=p.bias+d;s=p.irreducible+p.counts*b*b;return CoarseProfile(p.case_id,p.group,p.features,p.counts,b,s)


def _axial_grid(model,axial_features,coarse_shape):
    d=predict_calibration(model,axial_features)
    if len(d)!=coarse_shape[0]:raise ValueError('Axial/coarse Z geometry mismatch')
    return np.broadcast_to(d[:,None,None],coarse_shape)


def fit_hybrid(axial,coarse,axial_alpha=.1,coarse_alpha=.1):
    axis=fit_ridge(axial,axial_alpha);by={p.case_id:p for p in axial};residual=[after_correction(p,_axial_grid(axis,by[p.case_id].features,p.bias.shape)) for p in coarse]
    space=fit_coarse_ridge(residual,coarse_alpha) if coarse_alpha is not None else {'method':'identity'}
    return {'method':'hybrid','axial':axis,'spatial':space,'axial_alpha':axial_alpha,'coarse_alpha':coarse_alpha}


def fit_hybrid_neural(axial,coarse,names,axial_alpha=.1,epochs=40,lr=.001,width=24,device='cpu'):
    axis=fit_ridge(axial,axial_alpha);by={p.case_id:p for p in axial};residual=[after_correction(p,_axial_grid(axis,by[p.case_id].features,p.bias.shape)) for p in coarse]
    spatial=fit_coarse_neural(residual,names,epochs,lr,width,device=device)
    return {'method':'hybrid','axial':axis,'spatial':spatial,'axial_alpha':axial_alpha,'coarse_alpha':None}


def predict_hybrid(model,axial_features,coarse_features,device='cpu'):
    if model['method']=='ensemble':
        members=model['members'];weights=np.asarray(model['weights'],dtype=np.float64)
        if len(members)!=len(weights) or not len(members) or not np.isfinite(weights).all() or (weights<0).any() or not np.isclose(weights.sum(),1.):raise ValueError('Invalid hybrid ensemble weights')
        return sum(float(w)*predict_hybrid(m,axial_features,coarse_features,device) for w,m in zip(weights,members))
    d=_axial_grid(model['axial'],axial_features,coarse_features.shape[:3]);spatial=model['spatial']
    if spatial['method']=='cross_scale_neural':
        from validation.cross_scale_calibration import predict_cross_scale
        s=predict_cross_scale(spatial,axial_features,coarse_features,device)
    elif spatial['method']=='coarse_to_fine':
        from validation.hierarchical_calibration import predict_coarse_to_fine
        s=predict_coarse_to_fine(spatial,axial_features,coarse_features,device)
    else:s=predict_coarse(spatial,coarse_features,device)
    return d+s


def _check_moments(axial,coarse):
    by={p.case_id:p for p in axial}
    for p in coarse:
        a=by[p.case_id];n=p.counts.sum((1,2));s=p.sse.sum((1,2));b=(p.bias*p.counts).sum((1,2))
        if a.group!=p.group or not np.array_equal(a.counts,n) or not np.allclose(a.sse,s,rtol=1e-8,atol=1e-7) or not np.allclose(a.counts*a.bias,b,rtol=1e-8,atol=1e-7):raise ValueError(f'Axial and coarse moments disagree: {p.case_id}')


def _evaluate(model,coarse,axis):
    by={p.case_id:p for p in axis};rows=[]
    for p in coarse:
        delta=predict_hybrid(model,by[p.case_id].features,p.features);base=coarse_psnr(p,np.zeros_like(delta));actual=coarse_psnr(p,delta)
        rows.append({'case_id':p.case_id,'biological_group':p.group,'host_psnr_db':base,'corrected_psnr_db':actual,'delta_psnr_db':actual-base,'block_bias_oracle_psnr_db':coarse_psnr(p,-p.bias),
                     'corrected_mse_normalized':coarse_mse(p,delta),'correction_rms_normalized':float(np.sqrt((delta**2).mean()))})
    return {'scan_equal_mean':{k:fmean(r[k] for r in rows) for k in ('host_psnr_db','corrected_psnr_db','delta_psnr_db','block_bias_oracle_psnr_db')},'scans':rows}


def run(axial_root,coarse_roots,out,manifest,split_path,require_train):
    torch.set_num_threads(2);atr,ava,anames,ahost,_=load_profiles(axial_root,manifest,split_path,False);ctr,cva,cnames,block,chost=load_coarse_profiles(coarse_roots,manifest,split_path,require_train)
    if ahost!=chost:raise ValueError('Axial and coarse host differ')
    atr=[block_axial_profile(p,block[0]) for p in atr];ava=[block_axial_profile(p,block[0]) for p in ava];_check_moments(atr,ctr);_check_moments(ava,cva)
    groups={p.group for p in ctr};folds=group_folds(ctr,min(5,len(groups)));alphas=(.01,.1,1.,10.);axial_alphas=(.1,1.);out.mkdir(parents=True,exist_ok=True)
    if (out/'calibration.pt').exists():raise FileExistsError('Use new output directory')
    protocol={'scope':'train group CV hierarchical axial then spatial residual; full validation only; no test','manifest_sha256':sha256(manifest),'split_sha256':sha256(split_path),'host_sha256':chost,
        'train_count':len(atr),'val_count':len(ava),'train_case_ids':[p.case_id for p in atr],'val_case_ids':[p.case_id for p in ava], 'coarse_train_case_ids':[p.case_id for p in ctr],
        'axial_feature_names':anames,'coarse_feature_names':cnames,'block_zyx':list(block),'folds':[{'coarse_training':[p.case_id for p in a],'held_out_groups':sorted({p.group for p in b}),'held_out':[p.case_id for p in b]} for a,b in folds]}
    atomic_json(out/'protocol.json',protocol);scores={f'axial_{a:g}':[] for a in axial_alphas};scores.update({f'hybrid_{a:g}_{c:g}':[] for a in axial_alphas for c in alphas});scores['identity']=[]
    for i,(train,held) in enumerate(folds):
        heldgroups={p.group for p in held};axis=[p for p in atr if p.group not in heldgroups];by={p.case_id:p for p in axis};identity={'method':'hybrid','axial':{'method':'identity'},'spatial':{'method':'identity'}}
        scores['identity'].extend(_evaluate(identity,held,atr)['scans'])
        for alpha in axial_alphas:
            ax=fit_ridge(axis,alpha);base={'method':'hybrid','axial':ax,'spatial':{'method':'identity'}};scores[f'axial_{alpha:g}'].extend(_evaluate(base,held,atr)['scans'])
            residual=[after_correction(p,_axial_grid(ax,by[p.case_id].features,p.bias.shape)) for p in train];fitter=CoarseRidgeFitter(residual)
            for c in alphas:
                model={'method':'hybrid','axial':ax,'spatial':fitter.fit(c)};scores[f'hybrid_{alpha:g}_{c:g}'].extend(_evaluate(model,held,atr)['scans'])
            del fitter
        atomic_json(out/'cross_validation_progress.json',{'completed_folds':i+1,'total_folds':len(folds),'rows':scores});print('fold',i+1,flush=True)
    means={k:fmean(r['delta_psnr_db'] for r in v) for k,v in scores.items()};winner=max(means,key=means.get);atomic_json(out/'cross_validation.json',{'scores':means,'rows':scores});print(means,flush=True)
    if winner=='identity':model={'method':'hybrid','axial':{'method':'identity'},'spatial':{'method':'identity'}}
    else:
        terms=winner.split('_');model=fit_hybrid(atr,ctr,float(terms[1]),float(terms[2]) if len(terms)>2 else None)
    summary={'selected_by_train_group_cv':winner,'train_cv_delta_psnr_db':means[winner],'train_count':len(atr),'coarse_train_count':len(ctr),'val_count':len(ava),'validation':_evaluate(model,cva,ava)}
    atomic_save(out/'calibration.pt',{'kind':'hybrid_prior_calibration','host_sha256':chost,'feature_names':cnames,'axial_feature_names':anames,'block_zyx':list(block),'normalization_scale':.02,'model':model,'protocol':protocol,'summary':summary});atomic_json(out/'validation_results.json',summary);print(summary,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--axial-profiles',type=Path,required=True);p.add_argument('--coarse-profiles',type=Path,nargs='+',required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--manifest',type=Path,default=Path('/data2/liuyang/proj_2/rstar-stam-pida/data/manifest.jsonl'));p.add_argument('--split',type=Path,default=Path('/data2/liuyang/proj_2/rstar-stam-pida/data/scan_split.json'));p.add_argument('--require-train',type=int,default=39);a=p.parse_args();run(a.axial_profiles,a.coarse_profiles,a.out,a.manifest,a.split,a.require_train)
