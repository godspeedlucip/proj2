"""Small-data optimization proves software behavior, not CT image quality."""
from dataclasses import asdict
from pathlib import Path
import json
import os

import pytest
import torch


def translation_only_manifest(original, output):
    rows = [json.loads(line) for line in original.read_text().splitlines()]
    selected = []
    for row in rows:
        if row['extra']['kind'] != 'translation' or row['split'] == 'test': continue
        row['array_path'] = str((original.parent/row['array_path']).resolve())
        # Ten deterministic aliases give 300 optimizer updates over 30 epochs.
        for i in range(10 if row['split'] == 'train' else 1):
            copied = dict(row); copied['sample_id'] += f'_{i}'; selected.append(copied)
    output.write_text(''.join(json.dumps(r)+'\n' for r in selected), encoding='utf-8')
    return output


@pytest.mark.slow
def test_two_stage_fit_and_report(tmp_path):
    from marvel.config import load_config
    from marvel.data.synthetic import make_synthetic_dataset
    from marvel.data.cached import CachedDataset, collate_samples, slice_batch
    from marvel.models.mpnet import MPNet
    from marvel.pipeline import MarvelPipeline
    from marvel.training.engine import Trainer, seed_everything
    from marvel.training.stages import initialize_stage2
    from marvel.reconstruction.warp_sum import reconstruct
    root = Path(os.environ.get('MARVEL_ACCEPTANCE_DIR', str(tmp_path)))
    root.mkdir(parents=True, exist_ok=True)
    results = []; previous = None
    for stage, motion in ((1, '2d'), (2, '3d')):
        original = make_synthetic_dataset(root/f'data{stage}', motion=motion)
        manifest = translation_only_manifest(original, root/f'fit{stage}.jsonl')
        config = load_config(Path('configs/overfit.yaml'))
        config.training.stage = stage; config.training.epochs = 30; config.training.max_steps = 300
        config.training.checkpoint_every = 50; config.data.manifest = str(manifest)
        config.output.run_dir = str(root/f'stage{stage}')
        seed_everything(42); model = MPNet(config.model)
        if previous is not None: initialize_stage2(model, previous)
        pipeline = MarvelPipeline(model, 7, 1)
        trainer = Trainer(config, pipeline)
        train = CachedDataset(manifest, k=12, purpose='train', require_roi=True, split='train')
        val = CachedDataset(manifest, k=12, purpose='val', require_roi=True, split='val')
        sample = train[0]; batch = collate_samples([sample]); oracle = sample['oracle_displacement'][None]
        if stage == 1:
            z = 8; batch = slice_batch(batch, [z]); oracle = oracle[..., z:z+1, :, :]
        def error(pred): return float(((pred-batch.target).abs()*batch.valid_mask).sum()/batch.valid_mask.sum())
        with torch.no_grad():
            initial = error(pipeline(batch)['prediction'])
            oracle_error = error(reconstruct(batch.spar, oracle))
            zero_error = error(batch.fdk)
        result = trainer.fit(train, val)
        with torch.no_grad(): final = error(pipeline(batch)['prediction'])
        record = {'stage': stage, 'initial_l1': initial, 'final_l1': final, 'ratio': final/initial,
                  'zero_field_l1': zero_error, 'oracle_l1': oracle_error,
                  'steps': result.global_step, 'summary': asdict(result)}
        results.append(record)
        (root/'fit_results.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
        print(json.dumps(record), flush=True)
        assert oracle_error < 1e-5
        assert result.global_step <= 300
        assert final <= 0.5*initial
        previous = torch.load(result.best_checkpoint, map_location='cpu', weights_only=True)['model']


def test_full_paper_core_forward_backward_and_transition():
    from marvel.config import ModelConfig
    from marvel.models.mpnet import MPNet
    from marvel.training.stages import initialize_stage2
    m = MPNet(ModelConfig())
    m(torch.randn(1, 2, 12, 1, 32, 32)).square().mean().backward()
    assert m.head.weight.grad.abs().sum() > 0
    state = {n:v.detach().clone() for n,v in m.state_dict().items()}
    initialize_stage2(m, state)
    out = m(torch.randn(1, 2, 12, 3, 32, 32)); out.sum().backward()
    assert out.shape == (1, 12, 3, 3, 32, 32) and len(m.shape_trace) == 6


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA-enabled PyTorch / target GPU unavailable')
def test_paper_core_full_volume_gpu_step():
    from marvel.config import ModelConfig
    from marvel.models.mpnet import MPNet
    from marvel.pipeline import MarvelPipeline
    from marvel.contracts import Batch, SampleMeta
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(False)
    try:
        m = MPNet(ModelConfig()); m.configure_stage(2)
        p = MarvelPipeline(m, 7, 1, chunk_size=1).cuda()
        spar = torch.randn(1, 12, 96, 224, 224, device='cuda')
        fdk = spar.sum(1, keepdim=True)
        batch = Batch(spar, fdk, fdk, None, None, [SampleMeta('gpu-shape', 'synthetic')])
        output = p(batch)
        (output['prediction']-fdk).square().mean().backward()
        assert m.head.weight.grad.isfinite().all()
    finally:
        torch.use_deterministic_algorithms(previous)
