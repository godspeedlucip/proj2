"""Prefetch the next full scan while collecting the identical axial features."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import fcntl
import math
import os
from pathlib import Path
import torch
from rstar4d.data.contracts import validate_manifest,snapshot
from rstar4d.models import model_from_checkpoint
from rstar4d.inference.sliding_window import predict_volume
from rstar4d.training.checkpoint import load_checkpoint
from rstar4d.utils.io import atomic_json,read_json,sha256
from validation.evaluate_heart_main import TILE,OVERLAP,read_scan
from validation.collect_axial_profiles import observable_profiles,profile_labels
from validation.batched_prediction import predict_volume_batched
from validation.coarse_profiles import save_coarse_profile


def collect(checkpoint,out,gpu,split_name,parts,part,batch_size,coarse_block=None):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=str(gpu) or not torch.cuda.is_available():raise RuntimeError('GPU visibility mismatch')
    if split_name not in ('train','val') or not 0<=part<parts or batch_size<1:raise ValueError('Invalid split partition/batch')
    torch.set_num_threads(4);ck=load_checkpoint(checkpoint,False);manifest=Path(ck['manifest']);split=ck['split'];rows=validate_manifest(manifest,split,verified=manifest.with_name('verified_pairs.json'))
    if ck['data_snapshot']!=snapshot(rows,split):raise ValueError('Data snapshot mismatch')
    cases=sorted([r for r in rows if str(r['animal_id']) in split[split_name]],key=lambda r:r['case_id'])[part::parts]
    if not cases:raise ValueError('Empty partition')
    out.mkdir(parents=True,exist_ok=True);cd=out/'cases';cd.mkdir(exist_ok=True)
    protocol={'scope':'observable full axial profiles; train and validation only','split':split_name,'parts':parts,'part':part,
              'checkpoint_sha256':sha256(checkpoint),'manifest_sha256':sha256(manifest),'tile_zyx':list(TILE),'overlap_zyx':list(OVERLAP),
              'feature_stride_xy':4,'normalization':ck['normalization'],'feature_script_sha256':sha256(Path(__file__).with_name('collect_axial_profiles.py')),
              'script_sha256':sha256(Path(__file__)),'tile_batch_size':batch_size,'case_ids':[r['case_id'] for r in cases],
              'coarse_block_zyx':list(coarse_block) if coarse_block else None}
    def publish(phase,**fields):atomic_json(out/'live.json',{'phase':phase,'timestamp':datetime.now().astimezone().isoformat(timespec='seconds'),'pid':os.getpid(),'physical_gpu':gpu,**fields})
    with (out/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);(out/'pid').write_text(f'{os.getpid()}\n')
        if (out/'protocol.json').exists() and read_json(out/'protocol.json')!=protocol:raise ValueError('Different profile collection protocol')
        atomic_json(out/'protocol.json',protocol);model=model_from_checkpoint(ck).cuda().eval();scale=ck['normalization']['scale'];peak=(ck['config']['loss']['window'][1]-ck['config']['loss']['window'][0])/scale
        todo=[]
        for row in cases:
            path=cd/f"{row['case_id']}.json"
            if path.exists():
                p=read_json(path)
                if p['source_sha256']!=row['sha256'] or p['checkpoint_sha256']!=protocol['checkpoint_sha256']:raise ValueError('Stale profile')
                if coarse_block and (not p.get('coarse_profile') or sha256(out/p['coarse_profile'])!=p['coarse_sha256']):raise ValueError('Missing or changed coarse profile')
            else:todo.append(row)
        try:
            with ThreadPoolExecutor(max_workers=1) as reader:
                future=reader.submit(read_scan,todo[0]) if todo else None
                for i,row in enumerate(todo):
                    publish('collecting',case_id=row['case_id'],completed=len(cases)-len(todo)+i,total=len(cases));cbct,prior,gt,valid=future.result();future=reader.submit(read_scan,todo[i+1]) if i+1<len(todo) else None
                    if batch_size==1:pred=predict_volume(model,cbct,prior,ck['normalization'],tile=TILE,overlap=OVERLAP,device='cuda',amp=True)
                    else:pred=predict_volume_batched(model,cbct,prior,ck['normalization'],tile=TILE,overlap=OVERLAP,device='cuda',amp=True,batch_size=batch_size)
                    names,features=observable_profiles(pred,cbct,prior,scale,4);counts,bias,sse=profile_labels(pred,gt,valid,scale)
                    if not counts.sum():raise ValueError('Empty mask')
                    baseline=10*math.log10(peak**2/max(float(sse.sum()/counts.sum()),1e-20));oracle=10*math.log10(peak**2/max(float((sse-counts*bias*bias).sum()/counts.sum()),1e-20))
                    artifact={'case_id':row['case_id'],'source_sha256':row['sha256'],'checkpoint_sha256':protocol['checkpoint_sha256'],'split':split_name,
                              'feature_names':names,'features':features.tolist(),'valid_counts':counts.tolist(),'host_bias_normalized':bias.tolist(),'host_sse_normalized':sse.tolist(),
                              'host_psnr_db':baseline,'oracle_slice_bias_psnr_db':oracle,'physical_spacing_zyx':row['metadata'].get('output_spacing_zyx_mm')}
                    if coarse_block:
                        relative=Path('coarse')/f"{row['case_id']}.npz";n,b,s=save_coarse_profile(out/relative,pred,cbct,prior,gt,valid,scale,tuple(coarse_block))
                        if n.sum()!=counts.sum() or abs(float(s.sum()/n.sum())-float(sse.sum()/counts.sum()))>1e-8:raise ValueError('Coarse and axial moments differ')
                        corr=10*math.log10(peak**2/max(float((s-n*b*b).sum()/n.sum()),1e-20));artifact.update(coarse_profile=str(relative),coarse_sha256=sha256(out/relative),coarse_block_bias_oracle_psnr_db=corr)
                    atomic_json(cd/f"{row['case_id']}.json",artifact);print(row['case_id'],baseline,oracle,flush=True);del pred,cbct,prior,gt,valid
            publish('complete',completed=len(cases),total=len(cases))
        except BaseException as e:publish('failed',error=str(e));raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--gpu',type=int,required=True)
    p.add_argument('--split',choices=['train','val'],required=True);p.add_argument('--parts',type=int,default=1);p.add_argument('--part',type=int,default=0);p.add_argument('--tile-batch',type=int,default=1);p.add_argument('--coarse-block',nargs=3,type=int);a=p.parse_args();collect(a.checkpoint,a.out,a.gpu,a.split,a.parts,a.part,a.tile_batch,a.coarse_block)
