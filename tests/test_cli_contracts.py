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
