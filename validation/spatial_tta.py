"""Paper-inspired planar rotation/flip consistency diagnostic (validation crops).

Transforms are shared by all phases and both inputs, then inverted on the
prediction. They do not alter temporal order, Z or the metric mask. The
historical no-TTA protocol remains the comparison baseline; this measures a
separate inference candidate, not a training improvement or full test PSNR.
"""
import argparse
from collections import defaultdict
import os
from pathlib import Path
import time
import torch
from rstar4d.data.contracts import validate_manifest,snapshot
from rstar4d.data.sampling import PatchDataset
from rstar4d.models import model_from_checkpoint,forward_volume
from rstar4d.training.checkpoint import load_checkpoint
from rstar4d.training.trainer import _loader,reconstruction_statistics
from rstar4d.utils.io import atomic_json,sha256


def dihedral_group():return [(k,f) for k in range(4) for f in (False,True)]


def transform_xy(x,k,flip):
    if flip:x=torch.flip(x,(-1,))
    return torch.rot90(x,k,(-2,-1)).contiguous()


def inverse_xy(x,k,flip):
    x=torch.rot90(x,-k,(-2,-1))
    return (torch.flip(x,(-1,)) if flip else x).contiguous()


@torch.no_grad()
def ensemble_prediction(predict,x):
    all_sum=flip_sum=identity=None
    for k,f in dihedral_group():
        p=inverse_xy(predict(transform_xy(x,k,f)),k,f).float()
        if k==0 and not f:identity=p
        all_sum=p.clone() if all_sum is None else all_sum+p
        if k%2==0:flip_sum=p.clone() if flip_sum is None else flip_sum+p
    return {'identity':identity,'flips4':flip_sum/4.,'dihedral8':all_sum/8.}


def run(host_path,local_path,out,gpu):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=str(gpu) or not torch.cuda.is_available():raise RuntimeError('GPU visibility mismatch')
    torch.set_num_threads(4);host=load_checkpoint(host_path,False);local=load_checkpoint(local_path,False);manifest=Path(host['manifest']);split=host['split'];data=validate_manifest(manifest,split,verified=manifest.with_name('verified_pairs.json'))
    if host['data_snapshot']!=snapshot(data,split) or local['data_snapshot']!=host['data_snapshot'] or local['parent_checkpoint_sha256']!=sha256(host_path):raise ValueError('Unmatched host/local checkpoint data')
    samples=local['validation_samples']
    if len(samples)!=12 or samples!=host['validation_samples']:raise ValueError('Fixed original validation crop mismatch')
    rows=[r for r in data if str(r['animal_id']) in split['val']];cfg=local['config'];items=list(_loader(PatchDataset(rows,cfg,2,0,len(samples),samples),cfg,0,2));models={'host':model_from_checkpoint(host).cuda().eval(),'pida_v7':model_from_checkpoint(local).cuda().eval()}
    results={};metric_peak=cfg['loss']['window'][1]-cfg['loss']['window'][0];scale=cfg['normalization']['scale'];start=time.perf_counter()
    for model_name,model in models.items():
        series={k:defaultdict(lambda:{'sse':0.,'count':0}) for k in ('identity','flips4','dihedral8')}
        for i,item in enumerate(items):
            x=item['input'].cuda();target=item['target'].cuda();valid=item['valid'].cuda();cid=item['case_id'][0]
            with torch.autocast('cuda',enabled=cfg['amp']):preds=ensemble_prediction(lambda v:forward_volume(model,v),x)
            for label,p in preds.items():
                e=(p-target.float())[valid];series[label][cid]['sse']+=float(e.square().sum(dtype=torch.float64));series[label][cid]['count']+=int(valid.sum())
            print(model_name,i+1,len(items),cid,flush=True)
        metrics={k:reconstruction_statistics(v,metric_peak,scale) for k,v in series.items()};base=metrics['identity']['psnr_db'];results[model_name]={'metrics':metrics,'delta_vs_identity_db':{k:v['psnr_db']-base for k,v in metrics.items()}}
    atomic_json(out,{'scope':'12 fixed validation crops; 6 scans; planar input transforms and inverse output averaging; no test','host_sha256':sha256(host_path),'pida_sha256':sha256(local_path),
                    'samples':samples,'transforms':dihedral_group(),'seconds':time.perf_counter()-start,'results':results});print({k:v['delta_vs_identity_db'] for k,v in results.items()},flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--host',type=Path,required=True);p.add_argument('--local',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--gpu',type=int,required=True);a=p.parse_args();run(a.host,a.local,a.out,a.gpu)
