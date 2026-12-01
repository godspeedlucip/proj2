"""Export train-group-out-of-fold and validation-only frozen calibration maps.

The train maps are predictions from models fit without the held-out biological
subject, not GT correction fields. Validation maps use the preselected model
fit on the original training scans. The test split is never read or exported.
"""
import argparse
from pathlib import Path
import numpy as np
import torch
from rstar4d.data.contracts import validate_manifest
from rstar4d.utils.io import atomic_json,read_json,sha256
from validation.coarse_calibration import load_coarse_profiles,group_folds,fit_coarse_ridge,fit_coarse_neural,fit_coarse_transfer,fit_gated_transfer,predict_coarse,coarse_psnr
from validation.axial_calibration import load_profiles
from validation.hybrid_calibration import block_axial_profile,fit_hybrid,fit_hybrid_neural,predict_hybrid


def fit_model(saved,coarse,axial,names,device='cpu'):
    m=saved['model'];method=m['method']
    if saved['kind']=='hybrid_prior_calibration':
        if m['axial']['method']=='identity' and m['spatial']['method']=='identity':return m
        if m['spatial']['method']=='neural':
            q=m['spatial'];return fit_hybrid_neural(axial,coarse,names,m['axial_alpha'],q['epochs'],q['lr'],q['width'],device)
        return fit_hybrid(axial,coarse,m['axial_alpha'],m['coarse_alpha'])
    if method=='identity':return m
    if method=='ridge':return fit_coarse_ridge(coarse,m['alpha'],m['iterations'])
    if method=='neural':return fit_coarse_neural(coarse,names,m['epochs'],m['lr'],m['width'],device=device)
    if method=='prior_transfer':return fit_coarse_transfer(coarse,names,m['step_count'])
    if method=='gated_transfer':return fit_gated_transfer(coarse,names,m['epochs'],m['lr'],m['width'],device=device)
    raise ValueError('Unsupported calibration model for out-of-fold map generation')


def run(calibration,axial_root,coarse_roots,out,manifest,split_path,device):
    torch.set_num_threads(2);saved=torch.load(calibration,map_location='cpu',weights_only=True);p=saved['protocol'];mh=sha256(manifest);sh=sha256(split_path);split=read_json(split_path)
    if saved['kind'] not in ('coarse_prior_calibration','hybrid_prior_calibration') or p['manifest_sha256']!=mh or p['split_sha256']!=sh:raise ValueError('Calibration data identity differs')
    tr,va,names,block,host=load_coarse_profiles(coarse_roots,manifest,split_path,44)
    if len(tr)!=44 or set(p['train_case_ids'])!={x.case_id for x in tr} or saved['host_sha256']!=host or saved['feature_names']!=names or saved['block_zyx']!=list(block) or saved['normalization_scale']!=.02:raise ValueError('Expected final calibration trained on all44 original coarse train scans')
    if saved['kind']=='hybrid_prior_calibration' and set(p['coarse_train_case_ids'])!={x.case_id for x in tr}:raise ValueError('Hybrid spatial stage lacks full train coverage')
    axial=[];byax={}
    if saved['kind']=='hybrid_prior_calibration':
        at,av,an,ah,_=load_profiles(axial_root,manifest,split_path,False)
        if ah!=host or an!=saved['axial_feature_names']:raise ValueError('Hybrid axial data differs')
        axial=[block_axial_profile(x,block[0]) for x in at];byax={x.case_id:x for x in axial+[block_axial_profile(x,block[0]) for x in av]}
    rows={r['case_id']:r for r in validate_manifest(manifest,split,verified=manifest.with_name('verified_pairs.json'))};out.mkdir(parents=True,exist_ok=True);maps=out/'maps';maps.mkdir(exist_ok=True)
    if (out/'map_manifest.json').exists() or any(maps.iterdir()):raise FileExistsError('Use new immutable calibration map output')
    def predict(m,q):return predict_hybrid(m,byax[q.case_id].features,q.features,device) if saved['kind']=='hybrid_prior_calibration' else predict_coarse(m,q.features,device)
    results=[]
    def publish(q,m,kind,fold=None):
        row=rows[q.case_id];d=predict(m,q);shape=tuple(row['shape'][1:]);expected=tuple((n+k-1)//k for n,k in zip(shape,block))
        if d.shape!=expected or not np.isfinite(d).all():raise ValueError('Invalid predicted correction grid')
        f=maps/f'{q.case_id}.npz';np.savez_compressed(f,delta=d.astype(np.float32),shape_zyx=np.asarray(shape),block_zyx=np.asarray(block),source_sha256=np.asarray(row['sha256']))
        results.append({'case_id':q.case_id,'split':kind,'fold':fold,'biological_group':q.group,'source_sha256':row['sha256'],'map':str(f.relative_to(out)),'sha256':sha256(f),
                        'host_psnr_db':coarse_psnr(q,np.zeros_like(d)),'map_psnr_db':coarse_psnr(q,d)})
    folds=group_folds(tr,min(5,len({x.group for x in tr})));protocol=[]
    for i,(a,b) in enumerate(folds):
        groups={x.group for x in b};assert not {x.group for x in a}&groups;ax=[x for x in axial if x.group not in groups];m=fit_model(saved,a,ax,names,device)
        for q in b:publish(q,m,'train',i)
        protocol.append({'fold':i,'fit_train_case_ids':[x.case_id for x in a],'held_out_groups':sorted(groups),'held_out_case_ids':[x.case_id for x in b]});print('train OOF fold',i+1,len(folds),flush=True)
    expected_val={q['case_id']:q['corrected_psnr_db'] for q in saved['summary']['validation']['scans']}
    for q in va:
        publish(q,saved['model'],'val');assert abs(results[-1]['map_psnr_db']-expected_val[q.case_id])<1e-5
    if len(results)!=50 or len({r['case_id'] for r in results})!=50:raise ValueError('Expected exactly44 train and6 validation maps')
    data={'scope':'out-of-fold training predicted global residual maps and frozen validation inference maps; no test','host_sha256':host,'calibration_sha256':sha256(calibration),'manifest_sha256':mh,'split_sha256':sh,'normalization_scale':.02,'block_zyx':list(block),'train_count':44,'val_count':6,'folds':protocol,'cases':results}
    atomic_json(out/'map_manifest.json',data);print('exported',len(results),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--calibration',type=Path,required=True);p.add_argument('--axial-profiles',type=Path,required=True);p.add_argument('--coarse-profiles',nargs='+',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--manifest',type=Path,default=Path('/data2/liuyang/proj_2/rstar-stam-pida/data/manifest.jsonl'));p.add_argument('--split',type=Path,default=Path('/data2/liuyang/proj_2/rstar-stam-pida/data/scan_split.json'));p.add_argument('--device',choices=['cpu','cuda'],default='cpu');a=p.parse_args();run(a.calibration,a.axial_profiles,a.coarse_profiles,a.out,a.manifest,a.split,a.device)
