"""Measure RSTAR+STAM context limitation on the exact fixed validation voxels.

Only the observable input window is enlarged; the scored target, mask and
voxel region are unchanged. Context starts preserve the original downsample
alignment. This is a validation-only diagnostic, not a changed test metric.
"""
import argparse
from collections import defaultdict
import os
from pathlib import Path
import time
import h5py
import numpy as np
import torch
from rstar4d.data.contracts import validate_manifest,snapshot
from rstar4d.data.sampling import PatchDataset
from rstar4d.models import model_from_checkpoint,forward_volume
from rstar4d.training.checkpoint import load_checkpoint
from rstar4d.training.trainer import _loader,reconstruction_statistics
from rstar4d.utils.io import atomic_json,sha256


def enlarged_window(shape,origin,patch,context,alignment=(2,8,8)):
    if any(len(x)!=3 for x in (shape,origin,patch,context,alignment)):raise ValueError('Expected 3D window geometry')
    starts=[];crop=[]
    for n,o,p,c,a in zip(shape,origin,patch,context,alignment):
        if not (0<=o and o+p<=n and p<=c<=n and a>0 and p%a==c%a==0):raise ValueError('Invalid original or enlarged window')
        lo=max(0,o+p-c);hi=min(o,n-c);first=lo+(o-lo)%a;last=hi-(hi-o)%a
        if first>last:raise ValueError('No aligned context window')
        desired=o-(c-p)//2;start=min(last,max(first,first+round((desired-first)/a)*a));starts.append(int(start));crop.append(slice(int(o-start),int(o-start+p)))
    return starts,tuple(crop)


def read_context(row,origin,patch,context,normalization):
    starts,crop=enlarged_window(row['shape'][1:],origin,patch,context);sl=tuple(slice(o,o+k) for o,k in zip(starts,context))
    with h5py.File(row['path'],'r') as f:c=np.asarray(f['cbct'][(slice(None),)+sl],dtype=np.float32);p=np.asarray(f['prior'][sl],dtype=np.float32)
    x=np.stack(((c+normalization['offset'])/normalization['scale'],np.broadcast_to((p+normalization['offset'])/normalization['scale'],c.shape)))
    return torch.from_numpy(x.copy()).unsqueeze(0),crop


def run(host_path,out,gpu):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=str(gpu) or not torch.cuda.is_available():raise RuntimeError('GPU visibility mismatch')
    torch.set_num_threads(4);ck=load_checkpoint(host_path,False);manifest=Path(ck['manifest']);split=ck['split'];data=validate_manifest(manifest,split,verified=manifest.with_name('verified_pairs.json'))
    if ck['data_snapshot']!=snapshot(data,split) or len(ck['validation_samples'])!=12:raise ValueError('Fixed data/validation sample mismatch')
    rows=[r for r in data if str(r['animal_id']) in split['val']];by={r['case_id']:r for r in rows};cfg=ck['config'];samples=ck['validation_samples'];model=model_from_checkpoint(ck).cuda().eval()
    items=list(_loader(PatchDataset(rows,cfg,2,0,len(samples),samples),cfg,0,2));contexts={'native_16_128':(16,128,128),'wide_z32':(32,128,128),'wide_xy192':(16,192,192),'wide_3d':(32,192,192)}
    results={k:defaultdict(lambda:{'sse':0.,'count':0}) for k in contexts};seconds={k:0. for k in contexts};peak={k:0. for k in contexts}
    for i,item in enumerate(items):
        origin=item['origin'][0].tolist();patch=tuple(item['patch_shape'][0].tolist());cid=item['case_id'][0];target=item['target'].cuda();valid=item['valid'].cuda()
        if patch!=contexts['native_16_128']:raise ValueError('Unexpected fixed validation crop shape')
        for label,shape in contexts.items():
            t=time.perf_counter();torch.cuda.reset_peak_memory_stats()
            if shape==patch:x=item['input'].cuda();sl=tuple(slice(0,a) for a in patch)
            else:x,sl=read_context(by[cid],origin,patch,shape,cfg['normalization']);x=x.cuda()
            with torch.no_grad(),torch.autocast('cuda',enabled=cfg['amp']):p=forward_volume(model,x)[(slice(None),slice(None),slice(None))+sl]
            e=(p.float()-target.float())[valid];results[label][cid]['sse']+=float(e.square().sum(dtype=torch.float64));results[label][cid]['count']+=int(valid.sum());seconds[label]+=time.perf_counter()-t;peak[label]=max(peak[label],torch.cuda.max_memory_allocated()/1024**3);del x,p,e
        print(i+1,len(items),cid,flush=True)
    metric_peak=cfg['loss']['window'][1]-cfg['loss']['window'][0];scale=cfg['normalization']['scale'];metrics={k:reconstruction_statistics(v,metric_peak,scale) for k,v in results.items()};base=metrics['native_16_128']['psnr_db']
    atomic_json(out,{'scope':'12 fixed validation crops, same scored voxels, enlarged observable input context only, no test','host_sha256':sha256(host_path),'samples':samples,'contexts':contexts,
                     'metrics':metrics,'delta_vs_native_db':{k:v['psnr_db']-base for k,v in metrics.items()},'seconds':seconds,'peak_allocated_gib':peak});print({k:v['psnr_db']-base for k,v in metrics.items()},flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--host',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--gpu',type=int,required=True);a=p.parse_args();run(a.host,a.out,a.gpu)
