"""Independent test evaluator for every 10th immutable training checkpoint."""
import argparse,json,time,fcntl
from contextlib import contextmanager
from pathlib import Path
import numpy as np
import torch

from rstar_marvel.__main__ import _motion
from rstar_marvel.cache import CachedCase,_json
from rstar_marvel.checkpoint import load_motion,restore_motion
from rstar_marvel.full_eval import dynamic_phase,aggregate_case,due_epochs,evaluate_checkpoint,evaluate_checkpoints,WINDOW
from rstar_marvel.host import Ablation,load_parent,predict_host
from rstar4d.evaluation.image_metrics import image_metrics


def smoke(root):
    config_path=root/'configs/heart_main_gt_direct.json';config=json.loads(config_path.read_text())
    saved=load_motion(root/'train/last.pt')
    parent=load_parent(config['parent'],ablation=Ablation(**config['ablation']),device='cuda')
    adapter=_motion(config['motion'],config_path.parent,'cuda');restore_motion(saved,adapter,parent);adapter.eval()
    path=root/'smoke/patch_cache/round2_Stent_3_7550_Heart_with_contrast_back/patch_00'
    case=CachedCase(path);dynamic=[];coverage=[]
    for label in case.phases:
        short,spar,contributions=case.target(label)
        pred,cov=dynamic_phase(adapter,case.full_fdk,short,spar,contributions,case.grid,case.calibration,
                              tile=(16,64,64),overlap=(8,32,32))
        dynamic.append(pred);coverage.append(cov)
    cbct=torch.from_numpy(np.array(case.sparse_fdk))[None]
    prediction=predict_host(parent,cbct,torch.from_numpy(np.stack(dynamic))[None],tile=(16,64,64),overlap=(8,32,32),amp=False)[0,0].numpy()
    target=np.load(path/'target.npy');roi=np.load(path/'roi.npy');rows=[]
    for i,label in enumerate(case.phases):
        rows.append(image_metrics(prediction[i:i+1],target[i:i+1],roi[i:i+1],window=WINDOW,win_size=11,sigma=1.5))
    result={'complete':True,'validation_smoke_only':True,'epoch':saved['epoch'],'case_id':case.metadata['case_id'],
            'phase_count':len(case.phases),'motion_coverage':float(np.mean(coverage)),**aggregate_case(rows)}
    output=root/'test_metrics';output.mkdir(exist_ok=True);_json(output/'smoke_validation.json',result);print(result,flush=True)


@contextmanager
def claim_epochs(output,pending,batch_size,worker):
    """OS leases prevent two independent GPU workers from evaluating the same epoch."""
    directory=output/'locks';directory.mkdir(exist_ok=True);claimed=[]
    try:
        for ep in pending:
            fd=(directory/f'epoch_{ep:04d}.lock').open('a+')
            try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:fd.close();continue
            report=output/f'epoch_{ep:04d}'/'metrics.json'
            if report.exists() and json.loads(report.read_text()).get('complete'):
                fd.close();continue
            fd.seek(0);fd.truncate();fd.write(f'{worker}\n');fd.flush()
            claimed.append((ep,fd))
            if len(claimed)>=batch_size:break
        yield [ep for ep,_ in claimed]
    finally:
        for _,fd in claimed:fd.close()


def watch(root,worker='primary',batch_size=4):
    out=root/'test_metrics';out.mkdir(exist_ok=True)
    print('Watching every 10th archived checkpoint; full held-out 13-scan evaluation',flush=True)
    while True:
        pending=due_epochs(root/'train',out,10)
        if pending:
            free,_=torch.cuda.mem_get_info()
            if free<16*1024**3:
                print(f'Waiting for evaluation GPU memory; {free/2**30:.1f} GiB free, pending {pending}',flush=True)
                time.sleep(30);continue
            # Shared FDK/PAR extraction for a backlog of immutable snapshots.
            with claim_epochs(out,pending,batch_size,worker) as claimed:
                if claimed:
                    print(f'Worker {worker} claimed epochs {claimed}',flush=True)
                    evaluate_checkpoints(root,claimed)
                    continue
        status=json.loads((root/'train/status.json').read_text())
        if status.get('converged') and not pending:
            print('Training converged and all due periodic test checkpoints evaluated',flush=True);return
        time.sleep(30)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--epoch',type=int);p.add_argument('--smoke',action='store_true');p.add_argument('--worker',default='primary');p.add_argument('--batch-size',type=int,default=4);a=p.parse_args()
    if torch.cuda.device_count()!=1:raise RuntimeError('Expose exactly one physical GPU')
    torch.set_num_threads(4);print('Evaluation device',torch.cuda.get_device_name(0),flush=True)
    if a.smoke:smoke(a.root)
    elif a.epoch:evaluate_checkpoint(a.root,a.epoch)
    else:watch(a.root,a.worker,a.batch_size)
