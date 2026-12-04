from dataclasses import replace
from pathlib import Path
import json

import pytest
import torch


def example_batch():
    from marvel.contracts import Batch, SampleMeta
    p = torch.ones(1, 12, 2, 3, 4)
    return Batch(p, p.sum(1, keepdim=True), torch.ones(1, 1, 2, 3, 4),
                 torch.ones(1, 1, 2, 3, 4), torch.ones(1, 1, 2, 3, 4),
                 [SampleMeta(sample_id="case", subject_id="animal", source_kind="synthetic_contract")])


def test_config_defaults():
    from marvel.config import load_config
    c = load_config(Path("configs/paper_core_stage1.yaml"))
    assert c.model.k == 12
    assert c.model.channels == (8, 16, 32, 64, 96, 128)
    assert c.training.stage == 1
    assert c.motion.integration_steps == 7
    assert c.training.epochs == 30


def test_saved_json_config_round_trip(tmp_path):
    from marvel.config import load_config
    c = load_config(Path('configs/smoke.yaml'))
    p = tmp_path/'config.json'; p.write_text(json.dumps(c.to_dict()))
    assert load_config(p) == c


@pytest.mark.parametrize("content", ["wrong: 1", "model:\n  k: 0", "loss:\n  intensity_scale: 0", "training:\n  stage: 3"])
def test_invalid_config(tmp_path, content):
    from marvel.config import load_config
    p = tmp_path / "bad.yaml"
    p.write_text(content)
    with pytest.raises(ValueError):
        load_config(p)


@pytest.mark.parametrize('train_split,val_split', [('train', 'train'), ('train', 'test'), ('test', 'val')])
def test_training_split_selections_are_isolated(train_split, val_split):
    from marvel.config import ExperimentConfig
    c = ExperimentConfig()
    c.data.train_split, c.data.val_split = train_split, val_split
    with pytest.raises(ValueError, match='split'):
        c.validate()


def test_training_requires_target_but_inference_does_not():
    from marvel.contracts import validate_batch
    b = replace(example_batch(), target=None)
    with pytest.raises(ValueError, match="case.*target"):
        validate_batch(b, k=12, purpose="train", require_roi=True)
    validate_batch(b, k=12, purpose="infer", require_roi=False)


@pytest.mark.parametrize("fault", ["k", "nan", "roi", "binary", "empty_valid", "sum"])
def test_contract_rejects_invalid_samples(fault):
    from marvel.contracts import validate_batch
    b = example_batch()
    if fault == "k": b.spar = b.spar[:, :11]
    if fault == "nan": b.spar[0, 0, 0, 0, 0] = float("nan")
    if fault == "roi": b.coronary_mask = None
    if fault == "binary": b.coronary_mask.fill_(0.5)
    if fault == "empty_valid": b.valid_mask.zero_()
    if fault == "sum": b.fdk.zero_()
    with pytest.raises(ValueError, match="case"):
        validate_batch(b, k=12, purpose="train", require_roi=True)
