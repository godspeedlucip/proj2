"""Paired checkpoint comparison using the trainer's exact fixed validation crops."""
import argparse
from collections import defaultdict
from pathlib import Path
import os
import torch
from rstar4d.data.contracts import validate_manifest,snapshot
from rstar4d.data.sampling import PatchDataset
from rstar4d.models import model_from_checkpoint,forward_volume
from rstar4d.training.checkpoint import load_checkpoint
from rstar4d.training.trainer import reconstruction_statistics
from rstar4d.utils.io import atomic_json,sha256
from validation.evaluate_validation import parse_spec


def evaluate(reference,checkpoints,out,gpu):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=str(gpu) or not torch.cuda.is_available():raise RuntimeError('GPU visibility mismatch')
    torch.set_num_threads(4);ref=load_checkpoint(reference,False);cfg=ref['config'];manifest=Path(ref['manifest']);split=ref['split']
    rows=validate_manifest(manifest,split,verified=manifest.with_name('verified_pairs.json'));identity=snapshot(rows,split)
    if ref['data_snapshot']!=identity:raise ValueError('Data changed')
    val=[r for r in rows if r['case_id'] in split['val']];samples=ref['validation_samples']
    if {s['case_id'] for s in samples}!=set(split['val']) or any(s['case_id'] in split['test'] for s in samples):raise ValueError('Not the locked full validation crop set')
    models={};protocol={}
    for name,path in checkpoints.items():
        ck=load_checkpoint(path,False)
        if ck['data_snapshot']!=identity or ck['normalization']!=ref['normalization']:raise ValueError(f'Model data mismatch: {name}')
        models[name]=model_from_checkpoint(ck).cuda().eval();protocol[name]={'path':str(path.resolve()),'sha256':sha256(path),'epoch':ck.get('completed_epoch'),'composition':ck.get('composition')}
    stores={k:defaultdict(lambda:{'sse':0.,'count':0,'l1_sum':0.}) for k in models}
    dataset=PatchDataset(val,cfg,2,0,len(samples),samples)
    for i in range(len(dataset)):
        item=dataset[i];x=item['input'][None].cuda();target=item['target'][None].cuda();valid=item['valid'][None].cuda();cid=item['case_id'];scores={}
        for name,model in models.items():
            with torch.inference_mode(),torch.autocast('cuda',enabled=cfg['amp']):pred=forward_volume(model,x).float()
            residual=(pred-target)[valid];store=stores[name][cid];store['sse']+=float(residual.square().sum());store['count']+=int(valid.sum());store['l1_sum']+=float(residual.abs().sum())
            scores[name]=float(residual.square().mean())
        print(cid,item['origin'].tolist(),scores,flush=True)
    peak=cfg['loss']['window'][1]-cfg['loss']['window'][0];result={name:reconstruction_statistics(store,peak,cfg['normalization']['scale']) for name,store in stores.items()}
    baseline=result.get('stam',{}).get('psnr_db');host=result.get('v2_host',{}).get('psnr_db')
    summary={'scope':'same 12 fixed validation crops, NOT full volume or test','sampling_checkpoint_sha256':sha256(reference),
        'samples':samples,'checkpoints':protocol,'results':result,
        'delta_vs_stam_db':{name:r['psnr_db']-baseline for name,r in result.items()} if baseline is not None else {},
        'delta_vs_v2_host_db':{name:r['psnr_db']-host for name,r in result.items()} if host is not None else {}}
    out.parent.mkdir(parents=True,exist_ok=True);atomic_json(out,summary)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--reference',type=Path,required=True);p.add_argument('--checkpoint',action='append',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--gpu',type=int,required=True);a=p.parse_args();pairs=[parse_spec(spec) for spec in a.checkpoint];checkpoints=dict(pairs)
    if len(checkpoints)!=len(pairs):p.error('Duplicate checkpoint labels')
    evaluate(a.reference,checkpoints,a.out,a.gpu)
