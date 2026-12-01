"""Launch the frozen GT-direct PIDA run and record half-hour progress."""
import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

from rstar4d.training.checkpoint import checkpoint_alias, load_checkpoint
from rstar4d.utils.io import append_jsonl, atomic_json, read_json


def timestamp():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')


def repair_checkpoint_aliases(run):
    checkpoints = run / 'checkpoints'
    archives = sorted((checkpoints / 'epochs').glob('epoch_*.pt'))
    if not archives:
        return None
    latest = archives[-1]
    state = load_checkpoint(latest)
    identity = read_json(run / 'run_identity.json')
    if state['run_id'] != identity['run_id'] or state['signature'] != identity['signature']:
        raise ValueError(f'Checkpoint lineage does not match the run: {latest}')
    best = latest.with_name(f"epoch_{state['best_epoch']:04d}.pt")
    checkpoint_alias(best, checkpoints / 'best.pt')
    checkpoint_alias(latest, checkpoints / 'last.pt')
    return checkpoints / 'last.pt'


def summarize(run, trainer_pid, gpu, returncode):
    current = latest = convergence = None
    events = run / 'train.jsonl'
    if events.exists():
        with events.open() as rows:
            for row in rows:
                try:
                    event = json.loads(row)
                except json.JSONDecodeError:
                    continue
                kind = event['event']
                if kind == 'epoch':
                    latest, current = event, None
                    if event.get('convergence') is not None:
                        convergence = event['convergence']
                elif kind == 'epoch_start':
                    current = {'epoch': event['epoch'], 'draw': 0, 'draws': event['train_patches'],
                               'steps': event['steps']}
                elif kind == 'batch' and current and event['epoch'] == current['epoch']:
                    current.update(draw=event['draw'] + 1, steps=event['step'], loss=event['total'])
    archives = run / 'checkpoints' / 'epochs'
    try:
        gpu_info = subprocess.check_output(['nvidia-smi', '-i', str(gpu),
            '--query-gpu=memory.used,memory.free,utilization.gpu', '--format=csv,noheader,nounits'],
            text=True, stderr=subprocess.DEVNULL, timeout=10)
        gpu_memory = [int(value) for value in gpu_info.split(',')]
    except (OSError, ValueError, subprocess.SubprocessError):
        gpu_memory = None
    status_file = run / 'status.json'
    status = read_json(status_file) if status_file.exists() else {}
    return {'timestamp': timestamp(), 'trainer_pid': trainer_pid, 'physical_gpu': gpu,
            'returncode': returncode, 'status': status, 'latest_completed_epoch': latest,
            'current_epoch': current, 'convergence': convergence,
            'archive_count': sum(1 for _ in archives.glob('epoch_*.pt')),
            'gpu_used_free_mib_and_utilization_percent': gpu_memory}


def run_training(root, physical_gpu, parent):
    run, logs = root / 'train', root / 'logs'
    command = [sys.executable, '-B', '-u', '-m', 'rstar4d', 'train']
    command += ['--manifest', str(root / 'data/manifest.jsonl'), '--split', str(root / 'data/scan_split.json')]
    with (root / '.train.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if read_json(root / 'preflight/status.json')['completed_epoch'] < 2:
            raise RuntimeError('The two-epoch GPU preflight has not completed')
        resume = repair_checkpoint_aliases(run)
        if resume:
            command += ['--resume', str(resume)]
        else:
            command += ['--stage', '2', '--config', str(root / 'configs/heart_main_gt_direct.yaml'),
                        '--init-from-stam', str(parent), '--run-dir', str(run)]
        cuda_order = {'CUDA_DEVICE_ORDER': 'PCI_BUS_ID', 'CUDA_VISIBLE_DEVICES': str(physical_gpu)}
        env = {**os.environ, **cuda_order}
        with (logs / 'train.log').open('a', buffering=1) as output:
            trainer = subprocess.Popen(command, env=env, stdout=output, stderr=subprocess.STDOUT,
                                       pass_fds=(lock.fileno(),))
            (logs / 'train.pid').write_text(f'{trainer.pid}\n')
            (logs / 'supervisor.pid').write_text(f'{os.getpid()}\n')
            atomic_json(logs / 'launch.json', {'timestamp': timestamp(), 'trainer_pid': trainer.pid,
                'supervisor_pid': os.getpid(), 'physical_gpu': physical_gpu, 'command': command})
            deadline = time.monotonic() + 1800
            while True:
                code = trainer.poll()
                report = summarize(run, trainer.pid, physical_gpu, code)
                atomic_json(logs / 'live_progress.json', report)
                now = time.monotonic()
                if now >= deadline or code is not None:
                    append_jsonl(logs / 'periodic_progress.jsonl', report)
                    if code is not None:
                        return code
                    deadline += 1800
                try:
                    trainer.wait(timeout=max(.1, min(20, deadline - now)))
                except subprocess.TimeoutExpired:
                    pass


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--gpu', required=True, type=int)
    parser.add_argument('--parent', required=True, type=Path)
    args = parser.parse_args()
    raise SystemExit(run_training(args.root.resolve(), args.gpu, args.parent.resolve()))
