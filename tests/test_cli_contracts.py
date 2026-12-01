from types import SimpleNamespace
from pathlib import Path
import json

import pytest
import torch

from rstar_marvel import __main__ as cli


def test_parent_test_animals_can_stay_held_out(tmp_path, monkeypatch):
    exposed = {
        "cases": [{"animal_id": name} for name in ("parent_train", "parent_val", "test")],
        "split": {"train": ["parent_train"], "val": ["parent_val"], "test": ["test"]},
    }
    parent = SimpleNamespace(provenance={"data_snapshot": exposed})
    paths = ("target.npy", "roi.npy")
    for name in paths:
        (tmp_path / name).write_bytes(b"fixture")

    def case_at(path):
        return SimpleNamespace(metadata=dict(animal_id=path.name, case_id=path.name, intensity_domain="mu"),
                               metadata_path=tmp_path / paths[0])

    monkeypatch.setattr(cli, "CachedCase", case_at)
    train = dict(cache="train", target=paths[0], roi=paths[1])
    valid = dict(cache="valid", target=paths[0], roi=paths[1])
    rows = dict(train=[train], validation=[valid], test=[dict(cache="test")])
    split, _ = cli._dataset(tmp_path, rows, parent, engineering_fixture=False)
    assert split["test"][0]["animal_id"] == "test"

    rows["test"] = [dict(cache="parent_val")]
    with pytest.raises(ValueError, match="already saw"):
        cli._dataset(tmp_path, rows, parent, engineering_fixture=False)


def test_static_inference_checks_motion_checkpoint_parent(tmp_path, monkeypatch):
    checkpoint = tmp_path / "motion.pt"
    checkpoint.write_bytes(b"fixture checkpoint")
    monkeypatch.setattr(cli, "CachedCase", lambda _: SimpleNamespace(metadata={"intensity_domain": "mu"}))
    monkeypatch.setattr(cli, "load_motion", lambda _: {
        "ablation": {}, "parent_sha256": "original",
    })
    monkeypatch.setattr(cli, "load_parent", lambda *args, **kwargs: SimpleNamespace(
        provenance={"sha256": "different"},
    ))
    monkeypatch.setattr(cli, "infer_case", lambda *args, **kwargs: pytest.fail("Unexpected inference"))
    args = SimpleNamespace(cache=tmp_path, checkpoint=checkpoint, static=True, device="cpu")
    with pytest.raises(ValueError, match="parent fingerprint"):
        cli._predict(args, {"parent": "different.pt"}, tmp_path)


def test_prediction_records_selected_checkpoint_and_cache(tmp_path, monkeypatch):
    from rstar_marvel.host import Ablation, sha256

    checkpoint = tmp_path / "motion.pt"
    checkpoint.write_bytes(b"fixture checkpoint")
    cache_metadata = tmp_path / "cache.json"
    cache_metadata.write_text("{}", encoding="utf-8")
    cached = SimpleNamespace(metadata={"intensity_domain": "mu", "case_id": "case"}, metadata_path=cache_metadata)
    monkeypatch.setattr(cli, "CachedCase", lambda _: cached)
    monkeypatch.setattr(cli, "load_motion", lambda _: {"ablation": {"use_stam": True, "use_pida": True},
                                                      "parent_sha256": "parent"})
    monkeypatch.setattr(cli, "load_parent", lambda *a, **kw: SimpleNamespace(
        provenance={"sha256": "parent"}, ablation=Ablation(),
    ))
    monkeypatch.setattr(cli, "infer_case", lambda *a, **kw: (torch.ones(1), torch.ones(1), None, {}))
    args = SimpleNamespace(cache=tmp_path, checkpoint=checkpoint, static=True, device="cpu",
                           diagnostics=False, output=tmp_path / "prediction")
    cli._predict(args, {"parent": "parent.pt"}, tmp_path)
    report = json.loads((Path(args.output) / "prediction.json").read_text(encoding="utf-8"))
    assert report["motion_checkpoint_sha256"] == sha256(checkpoint)
    assert report["cache_sha256"] == sha256(cache_metadata)


def test_scan_policy_matches_frozen_parent_split_without_faking_animal_ids(tmp_path, monkeypatch):
    names = ['t', 'v', 'x']
    parent = SimpleNamespace(provenance={'data_snapshot': {
        'cases': [{'case_id': name, 'animal_id': name} for name in names],
        'split': {'train': ['t'], 'val': ['v'], 'test': ['x']},
    }})
    for name in ['target.npy', 'roi.npy']:
        (tmp_path / name).write_bytes(b'fixture')
    def case_at(path):
        return SimpleNamespace(metadata=dict(animal_id='same_real_animal', case_id=path.name,
                                             intensity_domain='mu'), metadata_path=tmp_path / 'target.npy')
    monkeypatch.setattr(cli, 'CachedCase', case_at)
    rows = {'train': [dict(cache='t', target='target.npy', roi='roi.npy')],
            'validation': [dict(cache='v', target='target.npy', roi='roi.npy')],
            'test': [dict(cache='x')]}
    split, _ = cli._dataset(tmp_path, rows, parent, engineering_fixture=False, split_policy='rstar4d_scan')
    assert split['train'][0]['animal_id'] == 'same_real_animal'
    rows['validation'][0]['cache'] = 'x'
    rows['test'][0]['cache'] = 'v'
    with pytest.raises(ValueError, match='parent scan split'):
        cli._dataset(tmp_path, rows, parent, engineering_fixture=False, split_policy='rstar4d_scan')


def test_train_epoch_protocol_samples_archives_and_poly_lr(tmp_path, monkeypatch):
    from rstar_marvel import train
    adapter = torch.nn.Linear(1, 1)
    adapter.source = 'test'
    parent = torch.nn.Linear(1, 1).requires_grad_(False)
    parent.normalization = {'scale': .02, 'offset': 0.}
    monkeypatch.setattr(cli, 'load_parent', lambda *a, **kw: parent)
    monkeypatch.setattr(cli, '_motion', lambda *a, **kw: adapter)
    a = tmp_path / 'a.npy'
    import numpy as np
    np.save(a, [0.])
    def row(i):
        return SimpleNamespace(metadata={'case_id': i}), a, a
    data = {'train': [row(f't{i}') for i in range(44)],
            'validation': [row(f'v{i}') for i in range(6)], 'test': []}
    monkeypatch.setattr(cli, '_dataset', lambda *a, **kw: ({}, data))
    (tmp_path / 'data.json').write_text('{}')
    monkeypatch.setattr(train, 'train_step', lambda *a, **kw: {'loss': 1.})
    monkeypatch.setattr(train, 'losses', lambda *a, **kw: (torch.tensor(1.), {}))
    def save(path, *a, **kw):
        path.write_text(str(kw['epoch']))
    monkeypatch.setattr(cli, 'save_motion', save)
    config = {'parent': 'parent.pt', 'motion': {}, 'dataset': 'data.json',
              'training': {'seed': 2026, 'learning_rate': .001, 'scan_fraction': .1,
                           'scheduler': 'poly', 'schedule': [dict(epochs=3, prior_weight=1., final_weight=1., smooth_weight=0.)],
                           'archive_epochs': True}}
    out = tmp_path / 'train'
    cli._train(SimpleNamespace(device='cpu', engineering_fixture=True, output=out, resume=None), config, tmp_path)
    records = [json.loads((out / f'epoch_{ep:04d}.json').read_text()) for ep in range(1, 4)]
    assert all(len(r['updates']) == 5 and len(r['validation_cases']) == 1 for r in records)
    assert records[0]['updates'] != records[1]['updates']
    assert records[0]['learning_rate'] == .001
    assert records[1]['learning_rate'] == pytest.approx(.001 * (2/3)**.9)
    assert all((out / 'checkpoints' / f'epoch_{ep:04d}.pt').is_file() for ep in range(1, 4))
    assert json.loads((out / 'status.json').read_text())['completed_epoch'] == 3
