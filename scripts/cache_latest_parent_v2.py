"""Cache latest frozen composite parent and full-scan source-phase contributions.

Only train/validation splits are allowed here. All inputs are read-only. Invoke
with the latest parent's source directory second in PYTHONPATH, after MARVEL.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import hashlib
import fcntl
import shutil
import json
import os
from pathlib import Path
import time
import h5py
import numpy as np
import torch
from rstar4d.models import model_from_checkpoint
from rstar4d.training.checkpoint import load_checkpoint
from rstar4d.inference.sliding_window import predict_volume
from validation.calibrated_prediction import correction_field,apply_correction
from validation.evaluate_calibrated import physical_psnr_metrics,validate_calibration
from rstar4d.data.contracts import validate_manifest,snapshot
from rstar_marvel.bridge import Grid
from rstar_marvel.phase_v2 import phase_partition
from rstar_marvel.prepare import Calibration,sum_error
from rstar_marvel.tigre_fdk import TigreFDK

OLD=Path('/data2/liuyang/proj_2/rstar-stam-pida/data')
DATA=Path('/data2/liuyang/proj_2/rstar-marvel/data')
SCALE=.02

def sha(path):
    d=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): d.update(b)
    return d.hexdigest()

def atomic_json(path, data):
    p=path.with_suffix('.tmp')
    p.write_text(json.dumps(data,indent=2,allow_nan=False))
    os.replace(p,path)

def load_frozen(provenance,device):
    proto=provenance['protocol']
    hp,cp=map(Path,(provenance['parent'],provenance['calibration']))
    assert sha(hp)==proto['host_sha256'] and sha(cp)==proto['calibration_sha256']
    manifest,sp=OLD/'manifest.jsonl',OLD/'scan_split.json'
    assert sha(manifest)==proto['manifest_sha256'] and sha(sp)==proto['split_sha256']
    split=json.loads(sp.read_text())
    assert split==json.loads((DATA/'scan_split.json').read_text())
    rows=validate_manifest(manifest,split,verified=manifest.with_name('verified_pairs.json'))
    host=load_checkpoint(hp,False)
    cal=torch.load(cp,map_location='cpu',weights_only=True)
    assert host['data_snapshot']==snapshot(rows,split)
    validate_calibration(cal,sha(hp),sha(manifest),sha(sp),rows,split,host['normalization']['scale'])
    model=model_from_checkpoint(host).to(device).eval().requires_grad_(False)
    return model,host['normalization'],cal,split

def phase_data(f, projection_path):
    meta=json.loads(f.attrs['metadata_json'])
    s=meta['original_reconstruction_config']['settings']
    sp=np.array(meta['output_spacing_zyx_mm'])
    shape=tuple(f['prior'].shape)
    grid=Grid.diagonal(shape,sp,tuple(-(np.array(shape)-1)*sp/2))
    radii=[s['n_detector_cols']*s['d_detector_col_mm']*s['dso_mm']/s['dsd_mm']/2-s['fov_mask_shrink_pixels']/2*d for d in sp[1:]]
    cal=Calibration(tuple(meta['calibration']['coefficients']),True)
    with h5py.File(projection_path,'r') as p:
        projections=p['mixed_line_integral'][:]
        angles=p['angles_rad'][:]
        labels=p['state_label'][:]
    phases=tuple(meta['phase_labels'])
    groups=phase_partition(labels,phases)
    spec={'grid':asdict(grid),'detector_shape_vu':list(projections.shape[1:]),
          'detector_spacing_vu_mm':[s['d_detector_row_mm'],s['d_detector_col_mm']],
          'dso_mm':s['dso_mm'],'dsd_mm':s['dsd_mm'],
          'padding_vu':[s['padding_row_pixels'],s['padding_col_pixels']],'fov_radius_yx_mm':radii}
    back,_=TigreFDK.from_manifest(spec)
    weighted=back.preprocess(projections,angles,short=False)
    return grid,cal,phases,groups,back,weighted

def cache_case(cid,split_name,out,provenance,model,norm,cal):
    start=time.perf_counter()
    case_dir=DATA/'cases'/cid
    final=out/f'{cid}.h5'
    report=out/f'{cid}.json'
    if final.exists() and report.exists():
        meta=json.loads(report.read_text())
        if meta['parent_sha256']!=provenance['checkpoint_sha256'] or meta['calibration_sha256']!=provenance['calibration_sha256']:
            raise ValueError(f'Stale cache {cid}')
        return meta
    if shutil.disk_usage(out).free < 12*1024**3:
        raise RuntimeError('Insufficient remaining disk space for MARVEL cache')
    print('START',split_name,cid,flush=True)
    temp=final.with_suffix('.partial')
    with h5py.File(case_dir/'paired.h5','r') as f:
        cbct,prior,target,valid=(f[k][:] for k in ('cbct','prior','target','valid_mask'))
        pred=predict_volume(model,cbct,prior,norm,tile=tuple(provenance['protocol']['tile_zyx']),overlap=tuple(provenance['protocol']['overlap_zyx']),device='cuda',amp=True)
        delta,geometry=correction_field(cal,pred,cbct,prior,device='cpu')
        apply_correction(pred,delta,geometry,norm['scale'],inplace=True)
        metrics=physical_psnr_metrics(pred,target,valid,.05)
        print('PARENT',cid,metrics['psnr_db'],'seconds',round(time.perf_counter()-start,1),flush=True)
        # Original physical predictions remain float32 for exact paired validation.
        # Training uses chunks, normalizing in memory rather than altering original data.
        with h5py.File(temp,'w') as o:
            o.attrs['case_id']=cid
            o.attrs['split']=split_name
            o.attrs['parent_sha256']=provenance['checkpoint_sha256']
            o.attrs['calibration_sha256']=provenance['calibration_sha256']
            z,y,x=prior.shape
            spatial=(min(z,16),min(y,64),min(x,64))
            typ='float16' if split_name=='train' else 'float32'
            # scale only to improve half precision for training arrays. Save parent physical / SCALE.
            o.attrs['normalization_scale']=SCALE
            parent=o.create_dataset('parent',shape=pred.shape,dtype=typ,chunks=(1,*spatial),compression='lzf')
            for i in range(len(pred)):parent[i]=pred[i]/SCALE
            del pred,cbct,target,valid,delta
            grid,calibrate,phases,groups,back,weighted=phase_data(f,case_dir/'projections.h5')
            raw=back.backproject(weighted,np.arange(sum(map(len,groups))))
            add=np.zeros_like(raw)
            parity=sum_error(prior,calibrate(raw))
            if parity.relative_l2>.01:raise RuntimeError(f'FDK parity failure {parity}')
            parts=o.create_dataset('phase_contrib',shape=(len(phases),*grid.shape),dtype='float16',chunks=(1,*spatial),compression='lzf')
            for i,g in enumerate(groups):
                a=back.backproject(weighted,g)
                add+=a
                parts[i]=a/SCALE
            additive=sum_error(raw,add)
            if additive.relative_l2>1e-4:raise RuntimeError(f'Phase decomposition failure {additive}')
            o.create_dataset('raw_fdk',data=raw/SCALE,dtype='float32',chunks=spatial,compression='lzf')
            o.attrs['grid_json']=json.dumps(asdict(grid))
            o.attrs['phases']=phases
            o.attrs['calibration_json']=json.dumps(asdict(calibrate))
            o.attrs['phase_view_counts']=[len(g) for g in groups]
            o.flush()
            del weighted,raw,add,prior
        os.replace(temp,final)
    data={'case':cid,'split':split_name,'parent_sha256':provenance['checkpoint_sha256'],'calibration_sha256':provenance['calibration_sha256'],
          'metrics':metrics,'grid':asdict(grid),'phases':phases,'phase_view_counts':[len(g) for g in groups],
          'prior_parity':asdict(parity),'phase_sum_error':asdict(additive),'seconds':time.perf_counter()-start,'cache_bytes':final.stat().st_size}
    atomic_json(report,data)
    print('DONE',cid,'PSNR',metrics['psnr_db'],'size_MB',round(data['cache_bytes']/1e6),'seconds',round(data['seconds'],1),flush=True)
    return data

def main(a):
    torch.set_num_threads(4)
    if not torch.cuda.is_available():raise RuntimeError('GPU required')
    prov=json.loads(a.provenance.read_text())
    model,norm,cal,split=load_frozen(prov,'cuda')
    print('Loaded exact frozen latest host and calibration',prov['checkpoint_sha256'],prov['calibration_sha256'],flush=True)
    a.out.mkdir(parents=True,exist_ok=True)
    cases=[(cid,s) for s in a.splits for cid in split[s]]
    items=cases[a.start_index:a.stop_index][a.part::a.parts]
    if a.limit:items=items[:a.limit]
    locks=a.out/'locks';locks.mkdir(exist_ok=True)
    for cid,s in items:
        with (locks/f'{cid}.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            cache_case(cid,s,a.out,prov,model,norm,cal)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--provenance',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--splits',nargs='+',choices=['train','val'],default=['val','train'])
    p.add_argument('--part',type=int,default=0);p.add_argument('--parts',type=int,default=1)
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--start-index',type=int,default=0);p.add_argument('--stop-index',type=int)
    main(p.parse_args())
