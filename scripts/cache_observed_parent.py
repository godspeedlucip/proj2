"""Independent frozen-parent replay/export. No projection files or PAR are opened."""
from __future__ import annotations
import argparse,hashlib,json,os,time
from pathlib import Path
import h5py
import numpy as np
import torch
from rstar_marvel.observed_data import DATA_ROOT,PARENT_ONLY_ROOT,ObservedScan,SCALE,SCHEMA

OLD=Path('/data2/liuyang/proj_2/rstar-stam-pida/data')

def sha(path):
    d=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):d.update(b)
    return d.hexdigest()
def atomic_json(path,data):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2,allow_nan=False));os.replace(tmp,path)
def check_provenance(p):
    if sha(p['parent'])!=p['checkpoint_sha256'] or sha(p['calibration'])!=p['calibration_sha256']:raise ValueError('Frozen parent changed')
def load_frozen_parent(p,device):
    from rstar4d.models import model_from_checkpoint
    from rstar4d.training.checkpoint import load_checkpoint
    from rstar4d.data.contracts import validate_manifest,snapshot
    from validation.evaluate_calibrated import validate_calibration
    check_provenance(p)
    proto=p['protocol'];manifest,sp=OLD/'manifest.jsonl',OLD/'scan_split.json'
    if sha(manifest)!=proto['manifest_sha256'] or sha(sp)!=proto['split_sha256']:raise ValueError('Parent split provenance')
    split=json.loads(sp.read_text())
    if split!=json.loads((DATA_ROOT/'scan_split.json').read_text()):raise ValueError('Split mismatch')
    rows=validate_manifest(manifest,split,verified=manifest.with_name('verified_pairs.json'))
    host=load_checkpoint(p['parent'],False);cal=torch.load(p['calibration'],map_location='cpu',weights_only=True)
    if host['data_snapshot']!=snapshot(rows,split):raise ValueError('Parent source snapshot mismatch')
    validate_calibration(cal,p['checkpoint_sha256'],sha(manifest),sha(sp),rows,split,host['normalization']['scale'])
    return model_from_checkpoint(host).to(device).eval().requires_grad_(False),host['normalization'],cal

def ready(out,cid):
    return (Path(out)/f'{cid}.h5').is_file() and (Path(out)/f'{cid}.json').is_file()
def _check_existing(out,cid,split,p):
    s=ObservedScan(cid,split,out)
    with h5py.File(s.parent_file,'r') as f:
        if set(f)!={'parent'} or f.attrs.get('schema')!=SCHEMA:raise ValueError('Parent cache must not contain diagnostic data')
    if s.report['parent_sha256']!=p['checkpoint_sha256'] or s.report['calibration_sha256']!=p['calibration_sha256']:raise ValueError('Stale parent')

def _attrs(f,cid,split,p):
    f.attrs.update(schema=SCHEMA,case_id=cid,split=split,parent_sha256=p['checkpoint_sha256'],
                   calibration_sha256=p['calibration_sha256'],normalization_scale=SCALE)
def export_parent(cid,split,existing,out,p):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if ready(out,cid):_check_existing(out,cid,split,p);return
    s=ObservedScan(cid,split,existing)
    if s.report['parent_sha256']!=p['checkpoint_sha256'] or s.report['calibration_sha256']!=p['calibration_sha256']:raise ValueError('Wrong parent')
    temp=out/f'{cid}.partial'
    with h5py.File(s.parent_file,'r') as src,h5py.File(temp,'w') as dst:
        _attrs(dst,cid,split,p);src.copy('parent',dst)
    os.replace(temp,out/f'{cid}.h5')
    atomic_json(out/f'{cid}.json',dict(s.report,schema=SCHEMA,source='independent_frozen_parent'))
    _check_existing(out,cid,split,p)
    print('EXPORTED',cid,flush=True)

def replay_parent(cid,split,out,p,model,norm,cal):
    from rstar4d.inference.sliding_window import predict_volume
    from validation.calibrated_prediction import correction_field,apply_correction
    from validation.evaluate_calibrated import physical_psnr_metrics
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if ready(out,cid):_check_existing(out,cid,split,p);return
    start=time.monotonic()
    with h5py.File(DATA_ROOT/'cases'/cid/'paired.h5','r') as f:
        cbct,prior=f['cbct'][:],f['prior'][:]
        pred=predict_volume(model,cbct,prior,norm,tile=tuple(p['protocol']['tile_zyx']),
                            overlap=tuple(p['protocol']['overlap_zyx']),device='cuda',amp=True)
        delta,geom=correction_field(cal,pred,cbct,prior,device='cpu');apply_correction(pred,delta,geom,norm['scale'],inplace=True)
        metrics=physical_psnr_metrics(pred,f['target'][:],f['valid_mask'][:],.05)
    temp=out/f'{cid}.partial'
    with h5py.File(temp,'w') as f:
        _attrs(f,cid,split,p)
        z,y,x=pred.shape[1:];ds=f.create_dataset('parent',shape=pred.shape,dtype='float32',
                    chunks=(1,min(z,16),min(y,64),min(x,64)),compression='lzf')
        for i in range(len(pred)):ds[i]=pred[i]/SCALE
    os.replace(temp,out/f'{cid}.h5')
    atomic_json(out/f'{cid}.json',dict(schema=SCHEMA,case=cid,split=split,parent_sha256=p['checkpoint_sha256'],
                calibration_sha256=p['calibration_sha256'],metrics=metrics,seconds=time.monotonic()-start))
    _check_existing(out,cid,split,p)
    print('PARENT REPLAY',cid,metrics['psnr_db'],flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--provenance',type=Path,required=True);a.add_argument('--existing',type=Path,required=True)
    a.add_argument('--out',type=Path,default=PARENT_ONLY_ROOT);a.add_argument('--splits',nargs='+',choices=['train','val'],default=['val'])
    a=a.parse_args();p=json.loads(a.provenance.read_text());check_provenance(p)
    split=json.loads((DATA_ROOT/'scan_split.json').read_text())
    for s in a.splits:
        for c in split[s]:export_parent(c,s,a.existing,a.out,p)
