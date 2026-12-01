"""Supervise real-data PIDA v2 smoke/resume, formal training and locked test.

All new outputs live in this isolated project. The original data and parent
checkpoint are opened read-only. A failed gate leaves explicit state and logs.
"""
import argparse
from datetime import datetime
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

import torch

from rstar4d.training.checkpoint import load_checkpoint
from rstar4d.utils.io import atomic_json, read_json, read_jsonl, sha256

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / 'runs/pida_v2_20261130'
DATA = ROOT / 'data'
PARENT = Path('/data2/liuyang/proj_2/rstar-stam/run/checkpoints/converged_best.pt')
PARENT_HASH = 'c72fe9a23c56819353248ccdf0aee2865b4746ff6d7c33ef7f0510eb671b2d93'


def timestamp():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def publish(phase, **details):
    atomic_json(ROOT/'workflow.json', {'phase':phase,'timestamp':timestamp(),
                'pid':os.getpid(),'physical_gpu':int(os.environ['CUDA_VISIBLE_DEVICES']), **details})


def train_command(run, config, stop=None):
    cmd=[sys.executable,'-B','-u','-m','rstar4d','train']
    last=run/'checkpoints/last.pt'
    if last.is_file():
        cmd += ['--resume',str(last)]
    else:
        if run.exists() and any(run.iterdir()):
            raise RuntimeError(f'Nonempty run without a resumable checkpoint: {run}')
        cmd += ['--stage','2','--config',str(config),'--manifest',str(DATA/'manifest.jsonl'),
                '--split',str(DATA/'scan_split.json'),'--init-from-stam',str(PARENT),'--run-dir',str(run)]
    if stop is not None: cmd+=['--stop-after-epoch',str(stop)]
    return cmd


def child_process(label, command, log):
    with log.open('a',buffering=1) as stream:
        stream.write(f'\n{timestamp()} {command}\n')
        child=subprocess.Popen(command,cwd=PROJECT,stdout=stream,stderr=subprocess.STDOUT)
        (ROOT/'logs'/f'{label}.pid').write_text(f'{child.pid}\n')
        publish(label, child_pid=child.pid, command=command, log=str(log))
        code=child.wait()
        if code: raise RuntimeError(f'{label} exited {code}; see {log}')


def check_smoke(run):
    first=load_checkpoint(run/'checkpoints/epochs/epoch_0001.pt')
    second=load_checkpoint(run/'checkpoints/epochs/epoch_0002.pt')
    parent=load_checkpoint(PARENT,False)
    a,b,p=first['state_dict'],second['state_dict'],parent['state_dict']
    new=[k for k in b if k.startswith('pida_da.')]
    fusion=[k for k in b if k.endswith('.pida_weight')]
    old=[k for k in p if not k.startswith('stam.')]
    assert second['pida_da']['version']==2 and second['completed_epoch']==2
    assert second['step']>first['step']>0 and second['parent_checkpoint_sha256']==PARENT_HASH
    assert len(fusion)==9 and any(not torch.equal(a[k],b[k]) for k in new)
    assert all(any(not torch.equal(a[k],b[k]) for k in fusion if k.startswith(f'conv{i}_2.')) for i in (5,6,7))
    assert all(torch.equal(p[k],a[k]) for k in old), 'Warmup modified the RSTAR backbone'
    assert any(not torch.equal(p[k],b[k]) for k in old), 'Unfrozen backbone did not update'
    assert all(torch.equal(p[k],b[k]) for k in p if k.startswith('stam.sam.'))
    assert first['stam']['param_groups']==['stam','pida_da']
    assert second['stam']['param_groups']==['stam','pida_da','backbone']
    assert first['config']['scheduler']==second['config']['scheduler']=='poly'
    assert second['scheduler']['last_epoch']==2 and second['scheduler']['power']==.9
    events=read_jsonl(run/'train.jsonl'); metrics=[e for e in events if e['event']=='epoch']
    info={'passed':True,'epochs':2,'optimizer_steps':second['step'],'parent_sha256':PARENT_HASH,
          'pida_scales':second['pida_da']['scales'],'sam_frozen':True,'all_fusion_scales_updated':True,
          'validation_psnr_db':[e['validation_psnr_db'] for e in metrics],
          'scheduler':'poly','poly_power':.9,'warmup_then_unfreeze_verified':True,
          'group_lrs':[e['group_lrs'] for e in metrics],
          'peak_allocated_gib':max(e['peak_allocated_gib'] for e in metrics),
          'amp_overflows':sum(e['amp_overflows'] for e in metrics)}
    atomic_json(ROOT/'real_smoke_poly_preflight.json',info)


def main(gpu):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=str(gpu): raise ValueError('Physical GPU visibility mismatch')
    if sha256(PARENT)!=PARENT_HASH: raise ValueError('STAM parent changed')
    torch.set_num_threads(4)
    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    root=ROOT; logs=root/'logs'; logs.mkdir(exist_ok=True)
    with (root/'workflow.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        (logs/'workflow.pid').write_text(f'{os.getpid()}\n')
        try:
            if not read_json(root/'data_preflight.json')['data_match']: raise RuntimeError('Data preflight failed')
            if not read_json(root/'gpu_benchmark_poly.json')['results'][0]['parameter_update']: raise RuntimeError('GPU preflight failed')
            smoke=root/'smoke_poly'; smoke_cfg=PROJECT/'configs/train/pig_stam_pida_v2_poly_smoke.yaml'
            if not (root/'real_smoke_poly_preflight.json').is_file():
                for epoch in (1,2):
                    if not (smoke/'checkpoints/epochs'/f'epoch_{epoch:04d}.pt').is_file():
                        child_process('smoke_poly',train_command(smoke,smoke_cfg,epoch),logs/'smoke_poly.log')
                check_smoke(smoke)
            run=root/'train'; config=PROJECT/'configs/train/pig_stam_pida_v2.yaml'
            if not (run/'status.json').is_file() or not read_json(run/'status.json').get('complete'):
                child_process('training',train_command(run,config),logs/'train.log')
            status=read_json(run/'status.json')
            if not status.get('complete'): raise RuntimeError(f'Unexpected incomplete formal training: {status}')
            checkpoint=run/'checkpoints/best.pt'
            # Keep the same validation-selected checkpoint fixed throughout held-out evaluation.
            from validation.evaluate_heart_main import score_test_set
            out=root/'evaluation'/'test'; (out/'cases').mkdir(parents=True,exist_ok=True)
            result=score_test_set(root,out,checkpoint,publish)
            atomic_json(root/'goal_evaluation.json',{'baseline_psnr_db':29.35400885308146,
                'target_psnr_db':32.35400885308146,'actual_psnr_db':result['scan_equal_mean']['psnr_db'],
                'delta_psnr_db':result['scan_equal_mean']['psnr_db']-29.35400885308146,
                'checkpoint_sha256':result['protocol']['checkpoint_sha256'],'summary':str(out/'summary.json')})
            publish('complete',summary=str(out/'summary.json'))
        except BaseException as exc:
            publish('failed',error=str(exc)); raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--gpu',type=int,required=True)
    main(parser.parse_args().gpu)
