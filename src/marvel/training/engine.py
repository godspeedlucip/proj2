from dataclasses import dataclass, asdict
from pathlib import Path
import json
import math
import random
import time

import numpy as np
import torch

from ..config import ExperimentConfig
from ..data.cached import CachedDataset, collate_samples, slice_batch, sample_plan, validate_subject_splits
from ..losses.objective import compute_loss
from ..evaluation.diagnostics import motion_diagnostics, image_metrics
from .stages import build_optimizer
from .schedule import learning_rate_at
from .checkpoint import save_checkpoint, restore_checkpoint, atomic_save, source_digest


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


@dataclass
class RunSummary:
    run_dir: str
    best_checkpoint: str
    last_checkpoint: str
    global_step: int
    best_val_loss: float
    device: str
    status: str


class Trainer:
    def __init__(self, config: ExperimentConfig, pipeline):
        self.config = config.validate()
        self.device = torch.device(config.runtime.device)
        if self.device.type == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but this PyTorch environment has no available CUDA device')
        if self.device.type not in {'cpu', 'cuda'}: raise ValueError('only cpu/cuda devices supported')
        torch.set_num_threads(config.runtime.threads)
        torch.use_deterministic_algorithms(config.runtime.deterministic)
        seed_everything(config.training.seed)
        pipeline.model.configure_stage(config.training.stage)
        self.pipeline = pipeline.to(self.device)
        self.optimizer = build_optimizer(pipeline.model, config.training)
        self.epoch = self.cursor = self.global_step = 0
        self.best_val_loss = float('inf'); self.best_model = None
        self.run_dir = Path(config.output.run_dir).resolve()
        self.data_fingerprints = {}; self.resume_info = None

    def _log(self, row):
        with (self.run_dir/'metrics.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row, allow_nan=False)+'\n')

    def _batch(self, dataset, sid, z):
        batch = collate_samples([dataset.by_id(sid)])
        if z is not None: batch = slice_batch(batch, [z])
        for m in batch.meta:
            if m.intensity_scale is not None and m.intensity_scale != self.config.loss.intensity_scale:
                raise ValueError(f'{sid}: intensity_scale differs from cached metadata')
        return batch.to(self.device)

    @torch.no_grad()
    def _validate(self, data):
        self.pipeline.eval()
        records, metric_records = [], []
        for sid, z in sample_plan(data, stage=self.config.training.stage, epoch=0, seed=self.config.training.seed, training=False):
            batch = self._batch(data, sid, z)
            out = self.pipeline(batch)
            loss = compute_loss(out['prediction'], out['velocity'], batch, self.config.loss, stage=self.config.training.stage)
            records.append({n: float(v) for n, v in loss.items()})
            metric_records.append(image_metrics(out['prediction'], batch))
        result = {n: sum(r[n] for r in records)/len(records) for n in records[0]}
        if not all(math.isfinite(v) for v in result.values()): raise FloatingPointError('nonfinite validation loss')
        # Average only available measurements; missing ROI coverage is never zero error.
        metrics = {}
        for key in set.intersection(*(set(r) for r in metric_records)):
            values = [r[key] for r in metric_records if r[key] is not None]
            metrics[key] = sum(values)/len(values) if values else None
        metrics['roi_sample_count'] = sum(r['roi_mae'] is not None for r in metric_records)
        self._log({'kind': 'validation', 'global_step': self.global_step, 'epoch': self.epoch,
                   'sample_count': len(records), 'metric_aggregation': 'mean_per_available_sample', **result, **metrics})
        if result['total'] < self.best_val_loss:
            self.best_val_loss = result['total']
            self.best_model = {n: p.detach().cpu().clone() for n, p in self.pipeline.model.state_dict().items()}
        self._write_best()
        self.pipeline.train()

    def _write_best(self):
        if self.best_model is not None:
            atomic_save({'format_version': 1, 'kind': 'weights', 'config': self.config.to_dict(),
                         'model': self.best_model, 'best_val_loss': self.best_val_loss, 'source_sha256': source_digest()}, self.run_dir/'best.pt')

    def fit(self, train_data: CachedDataset, val_data: CachedDataset, *, resume: Path | None = None) -> RunSummary:
        self.config.validate()
        if self.pipeline.intensity_scale != self.config.loss.intensity_scale:
            raise ValueError('pipeline/config intensity_scale mismatch')
        for identity in ('sample_id', 'subject_id'):
            train_ids = {getattr(m, identity) for m in train_data.records}
            val_ids = {getattr(m, identity) for m in val_data.records}
            if train_ids & val_ids:
                raise ValueError(f'training/validation {identity} overlap')
        validate_subject_splits(train_data.records + val_data.records)
        if any(m.split != self.config.data.train_split for m in train_data.records): raise ValueError('training split mismatch')
        if any(m.split != self.config.data.val_split for m in val_data.records): raise ValueError('validation split mismatch')
        if self.run_dir.exists() and any(self.run_dir.iterdir()) and resume is None:
            raise FileExistsError(f'run directory is not empty: {self.run_dir}')
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.data_fingerprints = {'train': train_data.fingerprint(), 'val': val_data.fingerprint()}
        if resume is not None:
            restore_checkpoint(resume, trainer=self)
            self._write_best()
        (self.run_dir/'config.json').write_text(json.dumps(self.config.to_dict(), indent=2), encoding='utf-8')
        env = {'torch': str(torch.__version__), 'numpy': np.__version__, 'device': str(self.device),
               'cuda_build': torch.version.cuda, 'source_sha256': source_digest(), 'resume': self.resume_info}
        (self.run_dir/'environment.json').write_text(json.dumps(env, indent=2), encoding='utf-8')
        if self.device.type == 'cuda': torch.cuda.reset_peak_memory_stats(self.device)
        current_sample = None
        try:
            while self.epoch < self.config.training.epochs:
                if self.config.training.max_steps is not None and self.global_step >= self.config.training.max_steps: break
                lr = learning_rate_at(self.epoch, self.config.training.epochs, self.config.training.lr_start, self.config.training.lr_end)
                for group in self.optimizer.param_groups: group['lr'] = lr
                plan = sample_plan(train_data, stage=self.config.training.stage, epoch=self.epoch, seed=self.config.training.seed, training=True)
                if not 0 <= self.cursor < len(plan): raise ValueError('checkpoint sample cursor outside epoch')
                sid, z = plan[self.cursor]; current_sample = sid
                batch = self._batch(train_data, sid, z)
                start = time.perf_counter(); self.pipeline.train(); self.optimizer.zero_grad(set_to_none=True)
                out = self.pipeline(batch)
                losses = compute_loss(out['prediction'], out['velocity'], batch, self.config.loss, stage=self.config.training.stage)
                if not torch.isfinite(losses['total']): raise FloatingPointError('nonfinite training loss')
                losses['total'].backward()
                gradients = [p.grad for p in self.pipeline.parameters() if p.grad is not None]
                if not gradients or any(not g.isfinite().all() for g in gradients): raise FloatingPointError('missing/nonfinite gradient')
                grad_norm = sum(g.detach().square().sum().item() for g in gradients)**0.5
                self.optimizer.step()
                if any(not p.isfinite().all() for p in self.pipeline.parameters()): raise FloatingPointError('nonfinite updated weights')
                self.global_step += 1; self.cursor += 1
                diagnostics = motion_diagnostics(out['displacement'], stage=self.config.training.stage)
                metrics = image_metrics(out['prediction'], batch)
                metrics['roi_sample_count'] = int(metrics['roi_mae'] is not None)
                row = {'kind': 'train', 'global_step': self.global_step, 'epoch': self.epoch, 'sample_id': sid, 'z_index': z,
                       'lr': lr, 'grad_norm': grad_norm, 'seconds': time.perf_counter()-start,
                       'sample_count': 1, 'device': str(self.device), **{n: v.detach().item() for n, v in losses.items()}, **diagnostics, **metrics}
                row['weighted_roi'] = row['roi_l1']*self.config.loss.roi_weight
                row['weighted_smoothness'] = row['smoothness']*self.config.loss.smoothness_weight
                row['peak_gpu_bytes'] = torch.cuda.max_memory_allocated(self.device) if self.device.type == 'cuda' else None
                self._log(row)
                end_epoch = self.cursor == len(plan)
                stopped = self.config.training.max_steps is not None and self.global_step >= self.config.training.max_steps
                if end_epoch:
                    self.epoch += 1; self.cursor = 0
                if end_epoch or stopped: self._validate(val_data)
                if end_epoch or stopped or self.global_step % self.config.training.checkpoint_every == 0:
                    save_checkpoint(self.run_dir/'last.pt', trainer=self)
            if self.best_model is None: self._validate(val_data)
            save_checkpoint(self.run_dir/'last.pt', trainer=self)
        except Exception as exc:
            (self.run_dir/'failure.json').write_text(json.dumps({'run_id': self.run_dir.name, 'sample_id': current_sample,
                                                               'global_step': self.global_step, 'error': str(exc)}, indent=2), encoding='utf-8')
            raise
        status = 'complete' if self.epoch >= self.config.training.epochs else 'step_limit'
        summary = RunSummary(str(self.run_dir), str(self.run_dir/'best.pt'), str(self.run_dir/'last.pt'), self.global_step,
                             self.best_val_loss, str(self.device), status)
        (self.run_dir/'summary.json').write_text(json.dumps(asdict(summary), indent=2), encoding='utf-8')
        return summary
