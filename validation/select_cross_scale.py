"""Prospective training-group CV for a longer spatial model and cross-scale FE.

Each independent candidate is fitted on the same five held biological groups,
then refitted on all training cases. The merger chooses a single model or a
fixed equal ensemble exclusively by the out-of-fold training correction PSNR,
then scores the selected model on the original six validation cases. It does
not load or evaluate any test image, feature or target.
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
from validation.axial_calibration import load_profiles,fit_ridge,group_folds
from validation.coarse_calibration import load_coarse_profiles,fit_coarse_neural,coarse_psnr
from validation.hybrid_calibration import block_axial_profile,after_correction,_axial_grid,_check_moments,predict_hybrid
from validation.cross_scale_calibration import fit_cross_scale
from validation.select_full_calibration import score

PROJECT=Path(__file__).resolve().parents[1];RUNS=PROJECT/'runs';DATA=Path('/data2/liuyang/proj_2/rstar-stam-pida/data')
BASE_SPECS={'hybrid_320':{'method':'standard','epochs':320,'width':24,'seed':2026},'cross_scale_200':{'method':'cross_scale','epochs':200,'width':24,'seed':2026}}
EXTENDED_SPECS={**BASE_SPECS,'cross_scale_400':{'method':'cross_scale','epochs':400,'width':32,'seed':2027},'cross_pyramid_300':{'method':'cross_scale','epochs':300,'width':32,'seed':2026,'pyramid':True}}
HIERARCHY_SPECS={**EXTENDED_SPECS,'hierarchy2':{'method':'hierarchical','factor':[2,2,2],'coarse_epochs':160,'epochs':240,'width':24,'seed':2026},'hierarchy4':{'method':'hierarchical','factor':[4,4,4],'coarse_epochs':180,'epochs':240,'width':24,'seed':2027}}
SPECS=BASE_SPECS


def load_data():
    manifest=DATA/'manifest.jsonl';split=DATA/'scan_split.json';atr,ava,anames,ahost,_=load_profiles(RUNS/'20261130_axial_profiles',manifest,split,False)
    tr,va,names,block,host=load_coarse_profiles([RUNS/'20261130_axial_profiles',RUNS/'20261130_coarse_profiles',RUNS/'20261130_coarse_backfill'],manifest,split,44)
    if len(tr)!=44 or len(atr)!=44 or len(va)!=6 or len(ava)!=6 or ahost!=host:raise ValueError('Require locked all44/all6 profiles')
    atr=[block_axial_profile(p,block[0]) for p in atr];ava=[block_axial_profile(p,block[0]) for p in ava];_check_moments(atr,tr);_check_moments(ava,va);folds=group_folds(tr,5)
    protocol={'scope':'all44 training biological groups; all6 validation after selection; no test','host_sha256':host,'manifest_sha256':sha256(manifest),'split_sha256':sha256(split),'feature_names':names,'axial_feature_names':anames,'block_zyx':list(block),'train_count':44,'val_count':6,'train_case_ids':[p.case_id for p in tr],'coarse_train_case_ids':[p.case_id for p in tr],'val_case_ids':[p.case_id for p in va],'candidates':SPECS,'folds':[{'train':[p.case_id for p in a],'held_out':[p.case_id for p in b],'held_out_groups':sorted({p.group for p in b})} for a,b in folds]}
    incumbent=read_json(RUNS/'20261130_full44_calibration_extended'/'protocol.json')
    for k in ('host_sha256','manifest_sha256','split_sha256','feature_names','axial_feature_names','block_zyx','train_case_ids','val_case_ids','folds'):
        if protocol[k]!=incumbent[k]:raise ValueError(f'Current and incumbent profile protocol differ: {k}')
    return tr,va,atr,ava,folds,protocol


def fit(spec,train,axis,protocol,device):
    ax=fit_ridge(axis,.1);by={p.case_id:p for p in axis};res=[after_correction(p,_axial_grid(ax,by[p.case_id].features,p.bias.shape)) for p in train]
    args={k:spec[k] for k in ('epochs','width','seed')};names=protocol['feature_names']
    if spec['method']=='hierarchical':
        from validation.hierarchical_calibration import fit_coarse_to_fine
        spatial=fit_coarse_to_fine(res,axis,names,protocol['axial_feature_names'],factor=spec['factor'],coarse_epochs=spec['coarse_epochs'],device=device,**args)
    elif spec['method']=='cross_scale':spatial=fit_cross_scale(res,axis,names,protocol['axial_feature_names'],device=device,pyramid=spec.get('pyramid',False),**args)
    else:spatial=fit_coarse_neural(res,names,device=device,**args)
    return {'method':'hybrid','axial':ax,'spatial':spatial,'axial_alpha':.1,'coarse_alpha':None}


def smoke(name,out,gpu):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=str(gpu) or not torch.cuda.is_available():raise RuntimeError('GPU visibility mismatch')
    torch.set_num_threads(2);tr,va,atr,ava,folds,p=load_data();train,_=folds[0];sample=sorted(train,key=lambda x:x.bias.size,reverse=True)[:4];ids={x.case_id for x in sample};axis=[x for x in atr if x.case_id in ids];spec={**SPECS[name],'epochs':2};
    if spec['method']=='hierarchical':spec['coarse_epochs']=2
    start=time.perf_counter();m=fit(spec,sample,axis,p,'cuda');result=score({'kind':'hybrid'},m,sample,axis,'cuda')
    spatial=m['spatial'];states=[spatial['coarse']['state_dict'],spatial['fine']['state_dict']] if spatial['method']=='coarse_to_fine' else [spatial['state_dict']]
    if any(not np.isfinite(r['corrected_psnr_db']) for r in result['scans']) or not all(all(torch.isfinite(v).all() for v in state.values()) and any(torch.count_nonzero(v).item() for k,v in state.items() if k.startswith('head.')) for state in states):raise ValueError('Real GPU short training did not produce finite nonzero residual weights')
    atomic_json(out/'smoke.json',{'candidate':name,'spec':spec,'physical_gpu':gpu,'device':torch.cuda.get_device_name(0),'train_ids':[x.case_id for x in sample],'coarse_shapes':[list(x.features.shape) for x in sample],'seconds':time.perf_counter()-start,'result':result,'common_protocol_sha256':sha256(RUNS/'20261130_full44_calibration_extended'/'protocol.json')});print('real short training passed',name,flush=True)


def run_candidate(name,out,gpu):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=str(gpu) or not torch.cuda.is_available():raise RuntimeError('GPU visibility mismatch')
    torch.set_num_threads(2);tr,va,atr,ava,folds,protocol=load_data();spec=SPECS[name];out.mkdir(parents=True,exist_ok=True);od=out/'oof';od.mkdir(exist_ok=True)
    def publish(phase,**fields):atomic_json(out/'live.json',{'phase':phase,'timestamp':datetime.now().astimezone().isoformat(timespec='seconds'),'pid':os.getpid(),'physical_gpu':gpu,**fields})
    with (out/'workflow.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);(out/'pid').write_text(f'{os.getpid()}\n');pp=out/'protocol.json';p={'common':protocol,'candidate':name,'spec':spec,'script_sha256':sha256(Path(__file__))}
        if pp.exists() and read_json(pp)!=p:raise ValueError('Existing candidate protocol differs')
        if (out/'model.pt').exists():raise FileExistsError('Candidate already complete')
        atomic_json(pp,p);by={x.case_id:x for x in atr};rows=[]
        try:
            for i,(train,held) in enumerate(folds):
                publish('cv',fold=i+1,total_folds=len(folds),candidate=name);start=time.perf_counter();heldgroups={x.group for x in held};axis=[x for x in atr if x.group not in heldgroups];m=fit(spec,train,axis,protocol,'cuda');fold_rows=[]
                for x in held:
                    d=predict_hybrid(m,by[x.case_id].features,x.features,'cuda');base=coarse_psnr(x,np.zeros_like(d));corrected=coarse_psnr(x,d);path=od/f'{x.case_id}.npy';tmp=od/f'{x.case_id}.tmp.npy';np.save(tmp,d,allow_pickle=False);os.replace(tmp,path)
                    fold_rows.append({'case_id':x.case_id,'fold':i,'biological_group':x.group,'delta_psnr_db':corrected-base,'correction_sha256':sha256(path)})
                rows.extend(fold_rows);atomic_json(out/'cross_validation_progress.json',{'completed_folds':i+1,'rows':rows});print(name,'fold',i+1,'delta',fmean(x['delta_psnr_db'] for x in fold_rows),'seconds',time.perf_counter()-start,flush=True);del m
            if {x['case_id'] for x in rows}!={x.case_id for x in tr} or len(rows)!=44:raise ValueError('Incomplete OOF predictions')
            cv={'rows':rows,'scan_equal_delta_psnr_db':fmean(x['delta_psnr_db'] for x in rows)};atomic_json(out/'cross_validation.json',cv);print(name,'CV delta',cv['scan_equal_delta_psnr_db'],flush=True)
            publish('fit_final',candidate=name);model=fit(spec,tr,atr,protocol,'cuda');atomic_save(out/'model.pt',{'protocol':p,'model':model});publish('complete',candidate=name);print(name,'complete',flush=True)
        except BaseException as e:publish('failed',error=str(e));raise


def select(roots,out):
    torch.set_num_threads(2);tr,va,atr,ava,folds,p=load_data();by={x.case_id:x for x in tr};roots=list(map(Path,roots));models={};maps={};scores={};fold_ids={x.case_id:i for i,(_,held) in enumerate(folds) for x in held}
    for root in roots:
        q=read_json(root/'protocol.json');name=q['candidate'];cv=read_json(root/'cross_validation.json');m=torch.load(root/'model.pt',map_location='cpu',weights_only=True)
        if name in models or name not in SPECS or {k:v for k,v in q['common'].items() if k!='candidates'}!={k:v for k,v in p.items() if k!='candidates'} or q['common']['candidates'] not in (BASE_SPECS,EXTENDED_SPECS,HIERARCHY_SPECS) or q['spec']!=SPECS[name] or q['common']['candidates'].get(name)!=q['spec'] or m['protocol']!=q:raise ValueError('Candidate protocol mismatch')
        rows=cv['rows'];ds={}
        if len(rows)!=44 or {r['case_id'] for r in rows}!=set(by):raise ValueError('Incomplete OOF maps')
        for r in rows:
            cid=r['case_id'];x=by[cid];path=root/'oof'/f'{cid}.npy';d=np.load(path,allow_pickle=False)
            if r['fold']!=fold_ids[cid] or r['biological_group']!=x.group or sha256(path)!=r['correction_sha256'] or abs((coarse_psnr(x,d)-coarse_psnr(x,np.zeros_like(d)))-r['delta_psnr_db'])>1e-8:raise ValueError('OOF data or metric mismatch')
            ds[cid]=d
        maps[name]=ds;models[name]=m['model'];scores[name]=cv['scan_equal_delta_psnr_db']
    if set(models)!=set(SPECS):raise ValueError('Require all predeclared candidate fits')
    ensembles={'equal_ensemble':list(BASE_SPECS)}
    if SPECS!=BASE_SPECS:ensembles.update({'ensemble_all4':list(EXTENDED_SPECS),'ensemble_cross3':[n for n in EXTENDED_SPECS if n.startswith('cross_')],'ensemble_new2':['cross_scale_400','cross_pyramid_300']})
    if SPECS==HIERARCHY_SPECS:ensembles.update({'ensemble_all6':list(HIERARCHY_SPECS),'ensemble_hierarchical2':['hierarchy2','hierarchy4'],'ensemble_cross_hier5':[n for n in SPECS if n!='hybrid_320'],'ensemble_hier_cross4':['cross_scale_400','cross_pyramid_300','hierarchy2','hierarchy4']})
    for ensemble,names in ensembles.items():
        weights=[1./len(names)]*len(names);models[ensemble]={'method':'ensemble','members':[models[n] for n in names],'weights':weights};maps[ensemble]={cid:sum(w*maps[n][cid] for w,n in zip(weights,names)) for cid in by}
    for n,d in maps.items():scores[n]=fmean(coarse_psnr(x,d[cid])-coarse_psnr(x,np.zeros_like(x.bias)) for cid,x in by.items())
    out.mkdir(parents=True,exist_ok=True);winner=max(scores,key=scores.get);model=models[winner];result=score({'kind':'hybrid'},model,va,ava,'cpu');incumbent=read_json(RUNS/'20261130_full44_calibration_extended'/'validation_results.json');summary={'selected_by_train_group_cv':winner,'train_cv_delta_psnr_db':scores[winner],'train_count':44,'coarse_train_count':44,'val_count':6,'validation':result,'incumbent_train_cv':incumbent['train_cv_delta_psnr_db'],'incumbent_validation_psnr_db':incumbent['validation']['scan_equal_mean']['corrected_psnr_db'],'out_of_fold_scores':scores}
    p={**p,'selected_candidate':winner,'candidate_model_sha256':{read_json(root/'protocol.json')['candidate']:sha256(root/'model.pt') for root in roots}}
    atomic_json(out/'protocol.json',p);atomic_json(out/'cross_validation.json',{'scores':scores});atomic_save(out/'calibration.pt',{'kind':'hybrid_prior_calibration','host_sha256':p['host_sha256'],'feature_names':p['feature_names'],'axial_feature_names':p['axial_feature_names'],'block_zyx':p['block_zyx'],'normalization_scale':.02,'model':model,'protocol':p,'summary':summary});atomic_json(out/'validation_results.json',summary);print(summary,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--candidate',choices=list(HIERARCHY_SPECS));p.add_argument('--extended',action='store_true');p.add_argument('--hierarchical',action='store_true');p.add_argument('--gpu',type=int);p.add_argument('--smoke',action='store_true');p.add_argument('--merge',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.hierarchical:SPECS=HIERARCHY_SPECS
    elif a.extended:SPECS=EXTENDED_SPECS
    if (a.candidate is None)==(a.merge is None):p.error('Choose candidate or merge')
    if a.candidate is not None and a.candidate not in SPECS:p.error('Extended candidate requires --extended')
    if a.candidate is not None:(smoke if a.smoke else run_candidate)(a.candidate,a.out,a.gpu)
    else:select(a.merge,a.out)
