"""PIDA-only normalized native residual v7 pilot on a fixed RSTAR+STAM host."""
import argparse
from datetime import datetime
import fcntl
import os
from pathlib import Path
import subprocess,sys
import torch
from rstar4d.utils.io import atomic_json,read_json,read_jsonl,sha256
from rstar4d.training.checkpoint import load_checkpoint

PROJECT=Path(__file__).resolve().parents[1]
ROOT=PROJECT/'runs/20261130_pilot'
V2=PROJECT.parents[1]/'runs/pida_v2_20261130/train'
V3=PROJECT.parent/'pida_fa_v3/runs/20261130_pilot/train'
V4=PROJECT.parent/'pida_flow_v4/runs/20261130_pilot/train'
DATA=Path('/data2/liuyang/proj_2/rstar-stam-pida/data')
COMPOSITION=PROJECT.parent/'pida_flow_v4_supervised/runs/20261130_pilot/composition_epoch13_2'
PARENT=COMPOSITION/'v2_host.pt'
CFG=PROJECT/'configs/train/pig_stam_pida_native_residual_v7.yaml'
CAL=PROJECT.parent/'pida_flow_v4_calibrated/runs/20261130_pilot/train'
V5=PROJECT.parent/'pida_multiref_v5/runs/20261130_pilot/train'
V6=PROJECT.parent/'pida_native_residual_v6/runs/20261130_pilot/train'


def preflight():
    from rstar4d.data.contracts import validate_manifest,validate_split,snapshot
    from rstar4d.config import validate_train
    from rstar4d.training.trainer import _validate_stage2_source
    from rstar4d.utils.io import read_json
    import yaml
    provenance=read_json(COMPOSITION/'provenance.json')
    parent=load_checkpoint(PARENT,False);parent_hash=sha256(PARENT)
    if parent_hash!=provenance['host_sha256'] or sha256(provenance['v2_path'])!=provenance['v2_sha256']:
        raise ValueError('Extracted host/source hash mismatch')
    rows=validate_manifest(DATA/'manifest.jsonl',verified=DATA/'verified_pairs.json')
    split=validate_split(rows,DATA/'scan_split.json');data=snapshot(rows,split)
    config=validate_train(yaml.safe_load(CFG.read_text()),2)
    _validate_stage2_source(parent,config,rows,data,paired=True)
    if {row['metadata']['temporal_topology'] for row in rows}!={'ordered_states'}:
        raise ValueError('This candidate uses ordered states and does not wrap at endpoints')
    counts={name:[row for row in rows if str(row['animal_id']) in ids] for name,ids in split.items()}
    atomic_json(ROOT/'data_preflight.json',{'data_match':True,'parent_sha256':parent_hash,
        'origin_v2_sha256':provenance['v2_sha256'],'host_epoch':provenance['host_epoch'],
        'scans':{name:len(items) for name,items in counts.items()},
        'phases':{name:sum(row['shape'][0] for row in items) for name,items in counts.items()}})


def publish(phase,**fields):
    atomic_json(ROOT/'workflow.json',{'phase':phase,'timestamp':datetime.now().astimezone().isoformat(timespec='seconds'),
        'pid':os.getpid(),'physical_gpu':int(os.environ['CUDA_VISIBLE_DEVICES']),**fields})


def train_to(epoch):
    run=ROOT/'train'; last=run/'checkpoints/last.pt'
    command=[sys.executable,'-B','-u','-m','rstar4d','train']
    if last.is_file():
        if load_checkpoint(last)['completed_epoch']>=epoch:return
        command+=['--resume',str(last)]
    else:
        if run.exists() and any(run.iterdir()):raise RuntimeError('Nonempty candidate run without checkpoint')
        command+=['--stage','2','--config',str(CFG),'--manifest',str(DATA/'manifest.jsonl'),'--split',str(DATA/'scan_split.json'),
                  '--init-from-stam',str(PARENT),'--run-dir',str(run)]
    command+=['--stop-after-epoch',str(epoch)]
    with (ROOT/'logs/train.log').open('a',buffering=1) as f:
        f.write(f'\n{command}\n');proc=subprocess.Popen(command,cwd=PROJECT,stdout=f,stderr=subprocess.STDOUT)
        (ROOT/'logs/train.pid').write_text(f'{proc.pid}\n');publish('training',child_pid=proc.pid,until_epoch=epoch,command=command)
        code=proc.wait()
        if code:raise RuntimeError(f'Candidate train exited {code}')


def main(gpu,until_epoch):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=str(gpu) or not torch.cuda.is_available():raise RuntimeError('GPU visibility mismatch')
    torch.set_num_threads(4)
    parent_hash=read_json(ROOT/'data_preflight.json')['parent_sha256']
    if sha256(PARENT)!=parent_hash:raise ValueError('Parent checkpoint changed')
    with (ROOT/'workflow.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);(ROOT/'logs/workflow.pid').write_text(f'{os.getpid()}\n')
        try:
            assert read_json(ROOT/'data_preflight.json')['data_match']
            assert read_json(ROOT/'gpu_benchmark.json')['results'][0]['parameter_update']
            assert read_json(ROOT/'real_signal_smoke.json')['passed']
            for epoch in (1,2): train_to(epoch)
            run=ROOT/'train'; first=load_checkpoint(run/'checkpoints/epochs/epoch_0001.pt');second=load_checkpoint(run/'checkpoints/epochs/epoch_0002.pt'); parent=load_checkpoint(PARENT,False)
            assert first['parent_checkpoint_sha256']==second['parent_checkpoint_sha256']==parent_hash
            assert second['pida_da']['version']==7 and second['step']>first['step']>0
            assert read_json(run/'validation_samples.json')==read_json(V2/'validation_samples.json'), 'Validation crops differ from v2'
            assert all(torch.equal(v,second['state_dict'][k]) for k,v in parent['state_dict'].items())
            assert first['stam']['param_groups']==second['stam']['param_groups']==['pida_da']
            assert any(not torch.equal(v,second['state_dict'][k]) for k,v in first['state_dict'].items() if k.startswith('pida_da.'))
            rows=[v for v in read_jsonl(run/'train.jsonl') if v['event'] in ('initial_validation','epoch')]
            v2rows=[v for v in read_jsonl(V2/'train.jsonl') if v['event'] in ('initial_validation','epoch') and v['epoch']<=2]
            v3rows=[v for v in read_jsonl(V3/'train.jsonl') if v['event'] in ('initial_validation','epoch') and v['epoch']<=2]
            v4rows=[v for v in read_jsonl(V4/'train.jsonl') if v['event'] in ('initial_validation','epoch') and v['epoch']<=2]
            calrows=[v for v in read_jsonl(CAL/'train.jsonl') if v['event'] in ('initial_validation','epoch') and v['epoch']<=2] if (CAL/'train.jsonl').exists() else []
            v5rows=[v for v in read_jsonl(V5/'train.jsonl') if v['event'] in ('initial_validation','epoch') and v['epoch']<=2]
            v6rows=[v for v in read_jsonl(V6/'train.jsonl') if v['event'] in ('initial_validation','epoch') and v['epoch']<=2]
            summary={'scope':'fixed-host PIDA-only two pilot epochs; no held-out test inference','v7_normalized_residual':[{k:v.get(k) for k in ('epoch','steps','validation_psnr_db','group_lrs','amp_overflows','train_prior_supervision_total','train_prior_pred_gate_mean','train_prior_oracle_alpha_mean','train_prior_common_loss','train_prior_phase_loss','train_prior_common_target_mse','train_prior_phase_target_mse','train_prior_common_pred_mse','train_prior_phase_pred_mse')} for v in rows if v['epoch']<=2],
                     'v6_native_residual':[{k:v.get(k) for k in ('epoch','steps','validation_psnr_db','group_lrs','amp_overflows','train_prior_common_pred_mse','train_prior_phase_pred_mse')} for v in v6rows],
                     'v5_multiref':[{k:v.get(k) for k in ('epoch','steps','validation_psnr_db','group_lrs','amp_overflows')} for v in v5rows],
                     'v4_calibrated':[{k:v.get(k) for k in ('epoch','steps','validation_psnr_db','group_lrs','amp_overflows')} for v in calrows],
                     'v2':[{k:v.get(k) for k in ('epoch','steps','validation_psnr_db','group_lrs','amp_overflows')} for v in v2rows],
                     'v3':[{k:v.get(k) for k in ('epoch','steps','validation_psnr_db','group_lrs','amp_overflows')} for v in v3rows],
                     'v4':[{k:v.get(k) for k in ('epoch','steps','validation_psnr_db','group_lrs','amp_overflows')} for v in v4rows],
                     'matched_validation':True,'all_host_parameters_frozen':True,'resume_verified':True,'parent_sha256':parent_hash}
            atomic_json(ROOT/'pilot_summary.json',summary)
            if until_epoch>2:train_to(until_epoch)
            publish('pilot_complete',summary=str(ROOT/'pilot_summary.json'))
        except BaseException as exc:publish('failed',error=str(exc));raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--gpu',type=int);p.add_argument('--preflight',action='store_true');p.add_argument('--until-epoch',type=int,default=2);args=p.parse_args()
    if args.preflight:preflight()
    else:
        if args.gpu is None:p.error('--gpu is required for training')
        main(args.gpu,args.until_epoch)
