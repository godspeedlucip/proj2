"""Score the selected GT-direct PIDA checkpoint on the original held-out scans."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import csv
import fcntl
import math
import os
from pathlib import Path
from statistics import fmean
import subprocess
import time

import h5py
import numpy as np
import torch

from rstar4d.config import load_config
from rstar4d.data.contracts import snapshot, validate_manifest
from rstar4d.evaluation.image_metrics import image_metrics
from rstar4d.inference.sliding_window import predict_volume
from rstar4d.models import model_from_checkpoint
from rstar4d.training.checkpoint import load_checkpoint
from rstar4d.utils.io import atomic_json, read_json, sha256
from validation.supervise_heart_main import timestamp


TILE = (16, 128, 128)
OVERLAP = (8, 64, 64)
METRICS = ('ssim', 'mse', 'rmse', 'psnr_db')
SCORE_WORKERS = 4


def read_scan(row):
    with h5py.File(row['path'], 'r') as source:
        return tuple(source[name][:] for name in ('cbct', 'prior', 'target', 'valid_mask'))


def submit_scores(pool, prediction, target, valid, config):
    edges = np.linspace(0, target.shape[1], SCORE_WORKERS + 1, dtype=int)
    return [pool.submit(image_metrics, prediction[:, lo:hi], target[:, lo:hi], valid[:, lo:hi],
                        config['window'], None, config['ssim_window'], config['sigma'])
            for lo, hi in zip(edges[:-1], edges[1:]) if lo < hi]


def aggregate_scan(futures, data_range):
    parts = [future.result() for future in futures]
    voxels = sum(part['valid_voxels'] for part in parts)
    centers = sum(part['ssim_centers'] for part in parts)
    if not voxels or not centers:
        raise ValueError('Test scan has no valid voxels or complete SSIM windows')
    mse = math.fsum(part['rmse'] ** 2 * part['valid_voxels'] for part in parts if part['valid_voxels']) / voxels
    ssim = math.fsum(part['ssim'] * part['ssim_centers'] for part in parts if part['ssim_centers']) / centers
    psnr = 10 * math.log10(data_range ** 2 / mse) if mse else 'inf'
    return {'valid_voxels': voxels, 'ssim_centers': centers,
            'ssim': ssim, 'mse': mse, 'rmse': math.sqrt(mse), 'psnr_db': psnr}


def publish_result(out, row, metrics):
    result = {'case_id': row['case_id'], 'source_sha256': row['sha256'], 'phases': row['shape'][0], **metrics}
    atomic_json(out / 'cases' / f"{row['case_id']}.json", result)


def score_test_set(root, out, checkpoint, publish):
    split_path = root / 'data/scan_split.json'
    split = read_json(split_path)
    manifest = root / 'data/manifest.jsonl'
    rows = validate_manifest(manifest, split, verified=manifest.with_name('verified_pairs.json'))
    test = [row for row in rows if row['case_id'] in split['test']]
    if len(test) != 13 or sum(row['shape'][0] for row in test) != 131:
        raise ValueError('Expected 13 original test scans and 131 phases')
    saved = load_checkpoint(checkpoint)
    if saved['data_snapshot'] != snapshot(rows, split) or not saved['pida_da']['enabled']:
        raise ValueError('Checkpoint does not match the paired data, split or PIDA model')
    config = load_config(Path(__file__).resolve().parents[1] / 'configs/metrics/pig_attenuation_v1.yaml', 'metrics')
    data_range = config['window'][1] - config['window'][0]
    protocol = {'checkpoint': str(checkpoint), 'checkpoint_sha256': sha256(checkpoint),
                'checkpoint_epoch': saved['completed_epoch'], 'split_sha256': sha256(split_path),
                'tile_zyx': list(TILE), 'overlap_zyx': list(OVERLAP), 'precision': 'cuda_amp',
                'metric_config': config, 'psnr_data_range_mm_inverse': data_range,
                'aggregation': 'scan_equal', 'test_case_ids': [row['case_id'] for row in test]}
    protocol_path = out / 'protocol.json'
    if protocol_path.exists() and read_json(protocol_path) != protocol:
        raise ValueError('Existing test metrics used a different checkpoint or protocol')
    atomic_json(protocol_path, protocol)
    todo = [row for row in test if not (out / 'cases' / f"{row['case_id']}.json").exists()]
    done = len(test) - len(todo)
    torch.set_num_threads(4)
    device = torch.device('cuda:0')
    model = model_from_checkpoint(saved).to(device)
    with ThreadPoolExecutor(max_workers=1) as reader, ThreadPoolExecutor(max_workers=SCORE_WORKERS) as scorer:
        scan = reader.submit(read_scan, todo[0]) if todo else None
        for index, row in enumerate(todo):
            publish('evaluating', completed=done, total=len(test), case_id=row['case_id'],
                    checkpoint_epoch=saved['completed_epoch'])
            begin = time.perf_counter()
            cbct, prior, target, valid = scan.result()
            scan = reader.submit(read_scan, todo[index+1]) if index+1 < len(todo) else None
            prediction = predict_volume(model, cbct, prior, saved['normalization'], tile=TILE,
                                        overlap=OVERLAP, device=device, amp=True)
            del cbct, prior
            metrics = aggregate_scan(submit_scores(scorer, prediction, target, valid, config), data_range)
            del prediction, target, valid
            publish_result(out, row, {**metrics, 'seconds': time.perf_counter() - begin})
            done += 1
            print(f"Scored {done}/{len(test)}: {row['case_id']}", flush=True)

    cases = [read_json(out / 'cases' / f"{row['case_id']}.json") for row in test]
    csv_path = out / 'per_scan.csv'
    temp = csv_path.with_suffix('.tmp')
    fields = ['case_id', 'phases', 'valid_voxels', 'ssim_centers', *METRICS]
    with temp.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(cases)
    temp.replace(csv_path)
    mean = {}
    for metric in METRICS:
        values = [row[metric] for row in cases]
        mean[metric] = 'inf' if 'inf' in values else fmean(values)
    result = {'scans': len(cases), 'phases': sum(row['phases'] for row in cases),
              'scan_equal_mean': mean, 'protocol': protocol}
    atomic_json(out / 'summary.json', result)
    return result


def run(root, gpu, archived_checkpoint=None):
    name = f'test_{archived_checkpoint.stem}' if archived_checkpoint else 'test'
    checkpoint = archived_checkpoint or root / 'train/checkpoints/best.pt'
    out = root / 'evaluation' / name
    (out / 'cases').mkdir(parents=True, exist_ok=True)
    logs = root / 'logs'
    log_prefix = 'evaluation_interim' if archived_checkpoint else 'evaluation'

    def publish(phase, **fields):
        atomic_json(logs / f'{log_prefix}_live.json', {'timestamp': timestamp(), 'phase': phase,
                    'pid': os.getpid(), 'physical_gpu': gpu, **fields})

    with (out / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (logs / f'{log_prefix}.pid').write_text(f'{os.getpid()}\n')
        try:
            training_guard = nullcontext() if archived_checkpoint else (root / '.train.lock').open('rb')
            with training_guard as training_lock:
                if training_lock is not None:
                    publish('waiting_training')
                    fcntl.flock(training_lock, fcntl.LOCK_SH)
                    status = read_json(root / 'train/status.json')
                    if not status.get('converged'):
                        raise RuntimeError(f'Training stopped before convergence: {status}')
                while True:
                    free = int(subprocess.check_output(['nvidia-smi', '-i', str(gpu),
                        '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True, timeout=10))
                    if free >= 8192:
                        break
                    publish('waiting_gpu', free_mib=free)
                    time.sleep(30)
                result = score_test_set(root, out, checkpoint, publish)
            publish('complete', completed=result['scans'], total=result['scans'], summary=str(out / 'summary.json'))
        except Exception as exc:
            publish('failed', error=str(exc))
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--checkpoint', type=Path, help='Measure an immutable epoch archive while training runs')
    args = parser.parse_args()
    root = args.root.resolve()
    checkpoint = args.checkpoint.resolve() if args.checkpoint else None
    if checkpoint and (checkpoint.parent != root / 'train/checkpoints/epochs' or not checkpoint.is_file()):
        parser.error('--checkpoint must be an existing archive in the run checkpoint directory')
    run(root, args.gpu, checkpoint)
