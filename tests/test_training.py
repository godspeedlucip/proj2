import json
from copy import deepcopy
from pathlib import Path

import pytest
import torch
import numpy as np


def setup_run(tmp_path, run_name, max_steps=4):
    from marvel.config import ExperimentConfig, ModelConfig
    from marvel.models.mpnet import MPNet
    from marvel.pipeline import MarvelPipeline
    from marvel.data.synthetic import make_synthetic_dataset
    from marvel.data.cached import CachedDataset
    from marvel.training.engine import Trainer
    manifest = tmp_path/'data'/'manifest.jsonl'
    if not manifest.exists(): make_synthetic_dataset(manifest.parent, k=4, shape=(8, 12, 12), motion='2d')
    c = ExperimentConfig(model=ModelConfig(k=4, channels=(2, 4, 4), profile='debug'))
    c.data.manifest = str(manifest); c.training.epochs = 4; c.training.max_steps = max_steps
    c.output.run_dir = str(tmp_path/run_name); c.training.checkpoint_every = 1
    torch.manual_seed(42)
    m = MPNet(c.model)
    pipeline = MarvelPipeline(m, 7, 1)
    trainer = Trainer(c, pipeline)
    train = CachedDataset(manifest, k=4, purpose='train', require_roi=True, split='train')
    val = CachedDataset(manifest, k=4, purpose='val', require_roi=True, split='val')
    return trainer, train, val


def test_pipeline_gradients_and_training_artifacts(tmp_path):
    from marvel.data.cached import collate_samples, slice_batch
    from marvel.losses.objective import compute_loss
    t, train, val = setup_run(tmp_path, 'run', 2)
    batch = slice_batch(collate_samples([train[1]]), [4])
    out = t.pipeline(batch)
    assert set(out) == {'prediction', 'velocity', 'displacement'}
    compute_loss(out['prediction'], out['velocity'], batch, t.config.loss, stage=1)['total'].backward()
    assert t.pipeline.model.head.weight.grad.abs().sum() > 0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for n,p in t.pipeline.model.named_parameters() if '.temporal.' in n)
    summary = t.fit(train, val)
    assert summary.global_step == 2 and summary.status == 'step_limit'
    assert Path(summary.best_checkpoint).is_file() and Path(summary.last_checkpoint).is_file()
    logs = [json.loads(line) for line in (Path(summary.run_dir)/'metrics.jsonl').read_text().splitlines()]
    assert any(l['kind'] == 'validation' for l in logs)


def test_exact_resume_matches_continuous(tmp_path):
    full, train, val = setup_run(tmp_path, 'full', 4)
    full.fit(train, val)
    partial, train, val = setup_run(tmp_path, 'partial', 2)
    first = partial.fit(train, val)
    resumed, train, val = setup_run(tmp_path, 'resumed', 4)
    final = resumed.fit(train, val, resume=Path(first.last_checkpoint))
    assert final.global_step == 4
    for a, b in zip(full.pipeline.parameters(), resumed.pipeline.parameters()):
        torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-8)
    assert full.epoch == resumed.epoch and full.cursor == resumed.cursor
    assert full.optimizer.param_groups[0]['lr'] == resumed.optimizer.param_groups[0]['lr']
    for a, b in zip(full.optimizer.state.values(), resumed.optimizer.state.values()):
        torch.testing.assert_close(a['step'], b['step'])
        torch.testing.assert_close(a['exp_avg'], b['exp_avg'])
    def next_loss(path):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        return next(r['total'] for r in rows if r['kind'] == 'train' and r['global_step'] == 3)
    assert next_loss(tmp_path/'full'/'metrics.jsonl') == pytest.approx(next_loss(tmp_path/'resumed'/'metrics.jsonl'), rel=1e-5)


def test_resume_rejects_incompatible_config(tmp_path):
    trainer, train, val = setup_run(tmp_path, 'a', 1)
    result = trainer.fit(train, val)
    other, train, val = setup_run(tmp_path, 'b', 2)
    other.config.loss.intensity_scale = 2
    with pytest.raises(ValueError, match='config'): other.fit(train, val, resume=Path(result.last_checkpoint))


def test_cuda_request_fails_without_silent_fallback(tmp_path):
    if torch.cuda.is_available(): pytest.skip('CPU-only behavior')
    from marvel.training.engine import Trainer
    t, _, _ = setup_run(tmp_path, 'c')
    c = deepcopy(t.config); c.runtime.device = 'cuda:0'
    with pytest.raises(RuntimeError, match='CUDA'): Trainer(c, t.pipeline)


def test_fit_rejects_overlapping_sample_identities(tmp_path):
    from marvel.data.cached import CachedDataset
    trainer, train, val = setup_run(tmp_path, 'overlap', 1)
    rows = [r for r in map(json.loads, val.manifest.read_text().splitlines()) if r['split'] == 'val']
    rows[0]['sample_id'] = train.records[0].sample_id
    for row in rows:
        row['array_path'] = str((val.manifest.parent/row['array_path']).resolve())
    manifest = tmp_path/'separate_val.jsonl'
    manifest.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    val = CachedDataset(manifest, k=4, purpose='val', require_roi=True, split='val')
    with pytest.raises(ValueError, match='overlap'):
        trainer.fit(train, val)
    assert not trainer.run_dir.exists()


def test_fit_revalidates_mutated_split_configuration(tmp_path):
    trainer, train, _ = setup_run(tmp_path, 'reused', 1)
    trainer.config.data.val_split = 'train'
    with pytest.raises(ValueError, match='split'):
        trainer.fit(train, train)
    assert not trainer.run_dir.exists()


@pytest.mark.parametrize('all_empty', [True, False])
def test_training_logs_missing_roi_and_aggregates_only_measured_cases(tmp_path, all_empty):
    from marvel.data.cached import collate_samples, sample_plan, slice_batch
    trainer, train, val = setup_run(tmp_path, 'roi_metrics', 1)
    for data in (train, val):
        for i, meta in enumerate(data.records):
            path = data.array_path(meta)
            with np.load(path, allow_pickle=False) as cache:
                arrays = {k: cache[k].copy() for k in cache.files}
            # All training ROIs empty; val has either zero or one measured case.
            arrays['coronary_mask'].fill(0 if data is train or all_empty or i == 0 else 1)
            np.savez_compressed(path, **arrays)
    trainer.fit(train, val)
    logs = [json.loads(line) for line in (trainer.run_dir/'metrics.jsonl').read_text().splitlines()]
    training = next(row for row in logs if row['kind'] == 'train')
    validation = next(row for row in logs if row['kind'] == 'validation')
    assert training['roi_l1'] == 0 and training['roi_mae'] is None
    assert training['roi_sample_count'] == 0
    assert validation['roi_sample_count'] == (0 if all_empty else 1)
    assert all(np.isfinite(validation[k]) for k in ('mae', 'rmse'))
    if all_empty:
        assert validation['roi_mae'] is None
    else:
        errors = []
        with torch.no_grad():
            for sid, z in sample_plan(val, stage=1, epoch=0, seed=42, training=False):
                batch = slice_batch(collate_samples([val.by_id(sid)]), [z])
                roi = batch.valid_mask*batch.coronary_mask
                if roi.sum() > 0:
                    error = (trainer.pipeline(batch)['prediction']-batch.target).abs()
                    errors.append(float((error*roi).sum()/roi.sum()))
        assert len(errors) == 1
        assert validation['roi_mae'] == pytest.approx(errors[0])
