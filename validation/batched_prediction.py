"""Same sliding-window geometry and Gaussian accumulation, batched tile inference."""
import argparse
import contextlib
from itertools import product
import math
import os
from pathlib import Path
import time
import h5py
import numpy as np
import torch
from rstar4d.data.contracts import validate_manifest,snapshot
from rstar4d.inference.sliding_window import starts,gaussian_weight,predict_volume
from rstar4d.models import model_from_checkpoint,forward_volume
from rstar4d.training.checkpoint import load_checkpoint
from rstar4d.utils.io import atomic_json,sha256


def predict_volume_batched(model,cbct,prior,normalization,tile=(16,128,128),overlap=(8,64,64),device='cpu',amp=True,batch_size=4):
    if cbct.ndim!=4 or prior.shape!=cbct.shape[1:] or batch_size<1 or getattr(model,'stage',2)!=2:raise ValueError('Expected Stage II TZYX images and positive batch')
    model.eval();device=torch.device(device);t,z,y,x=cbct.shape;scale=normalization['scale'];offset=normalization['offset']
    positions=[starts(n,k,o,a) for n,k,o,a in zip((z,y,x),tile,overlap,(2,8,8))]
    result=np.zeros(cbct.shape,np.float32);denominator=np.zeros((z,y,x),np.float32);weight=gaussian_weight(tile);inputs=[];meta=[]
    def flush():
        if not inputs:return
        tensor=torch.from_numpy(np.ascontiguousarray(np.stack(inputs))).to(device)
        autocast=torch.cuda.amp.autocast() if device.type=='cuda' and amp else contextlib.nullcontext()
        with torch.no_grad(),autocast:output=forward_volume(model,tensor)
        if not torch.isfinite(output).all():raise FloatingPointError('Nonfinite prediction')
        values=output[:,0].float().cpu().numpy()
        for v,(slices,real) in zip(values,meta):
            clipped=tuple(slice(0,n) for n in real);w=weight[clipped]
            result[(slice(None),)+slices]+=v[(slice(None),)+clipped]*w;denominator[slices]+=w
        inputs.clear();meta.clear()
    for origin in product(*positions):
        slices=tuple(slice(a,min(a+k,n)) for a,k,n in zip(origin,tile,(z,y,x)));real=tuple(s.stop-s.start for s in slices)
        c=np.asarray(cbct[(slice(None),)+slices],dtype=np.float32);p=np.asarray(prior[slices],dtype=np.float32);pads=[(0,k-n) for k,n in zip(tile,real)]
        c=np.pad(c,[(0,0)]+pads,mode='edge');p=np.pad(p,pads,mode='edge')
        inputs.append(np.stack([(c+offset)/scale,np.broadcast_to((p+offset)/scale,c.shape)]));meta.append((slices,real))
        if len(inputs)>=batch_size:flush()
    flush()
    if not np.all(denominator>0):raise RuntimeError('Uncovered inference voxels')
    np.divide(result,denominator[None],out=result);result*=scale;result-=offset;return result


def benchmark(checkpoint,out,gpu,batch_size):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=str(gpu) or not torch.cuda.is_available():raise RuntimeError('GPU visibility mismatch')
    torch.set_num_threads(4);ck=load_checkpoint(checkpoint,False);manifest=Path(ck['manifest']);split=ck['split'];rows=validate_manifest(manifest,split,verified=manifest.with_name('verified_pairs.json'))
    if ck['data_snapshot']!=snapshot(rows,split):raise ValueError('Data mismatch')
    row=next(r for r in rows if str(r['animal_id']) in split['train']);shape=tuple(min(a,b) for a,b in zip((32,192,192),row['shape'][1:]));origin=tuple((n-k)//2 for n,k in zip(row['shape'][1:],shape));sl=tuple(slice(a,a+k) for a,k in zip(origin,shape))
    with h5py.File(row['path'],'r') as f:
        c=f['cbct'][(slice(None),)+sl];p=f['prior'][sl];gt=f['target'][(slice(None),)+sl];valid=f['valid_mask'][(slice(None),)+sl].astype(bool)
    model=model_from_checkpoint(ck).cuda().eval();kwargs={'tile':(16,128,128),'overlap':(8,64,64),'device':'cuda','amp':True}
    times=[];pred=[];peaks=[]
    for run in (lambda:predict_volume(model,c,p,ck['normalization'],**kwargs),lambda:predict_volume_batched(model,c,p,ck['normalization'],batch_size=batch_size,**kwargs)):
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter();a=run();torch.cuda.synchronize();times.append(time.perf_counter()-start);pred.append(a);peaks.append(torch.cuda.max_memory_allocated()/1024**3)
    diff=pred[1].astype(np.float64)-pred[0];peak=ck['config']['loss']['window'][1]-ck['config']['loss']['window'][0]
    scores=[10*math.log10(peak**2/max(float(np.mean((a[valid].astype(np.float64)-gt[valid])**2)),1e-20)) for a in pred]
    result={'scope':'same real training subvolume and tile positions, benchmark only','checkpoint_sha256':sha256(checkpoint),'case_id':row['case_id'],'origin':origin,'shape':list(c.shape),
            'batch_size':batch_size,'seconds':times,'speedup':times[0]/times[1],'peak_allocated_gib':peaks,'max_abs_mm_inverse':float(np.abs(diff).max()),
            'rms_mm_inverse':float(np.sqrt(np.mean(diff**2))),'psnr_db':scores,'psnr_difference_db':scores[1]-scores[0]}
    atomic_json(out,result);print(result,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--gpu',type=int,required=True);p.add_argument('--batch-size',type=int,default=4);a=p.parse_args();benchmark(a.checkpoint,a.out,a.gpu,a.batch_size)
