"""Check the original split and training files, and cache only pooled FDK and Prior."""

import fcntl
import os
import time
from pathlib import Path

import numpy as np
import torch

from rstar4d.utils.io import atomic_json, canonical_hash, read_json, read_jsonl, sha256

from .context import FACTOR, PATCHES, STEPS, context_volume
from .paths import DATA, LOW, OUT
from .reader import b2nd
from .reader.settings import settings

INDEX = DATA / "index"
SNAPSHOT = INDEX / "plan.json"
# Canonical hash of the reference 47/13 split, independent of the old data root.
SPLIT_SHA = "fcf23aca78f6ff8621a68f3f0df14d9187767a74f6aa5bfe3cc251ba4bfffb47"


def stamp(row):
    return {k: list(b2nd.stamp(Path(row["b2nd"]) / (k + ".b2nd"), True)) for k in b2nd.KEYS}


def source():
    cfg = settings("gt_direct_no", 1, reader="memmap")
    cfg.update(
        data=str(INDEX),
        pipeline="nnunet",
        b2nd_policy="chunks",
        no_validation=True,
        validation_samples_per_case=0,
        stage1_patch=[1, 256, 256],
        device="cpu",
        profile_transfer=False,
        window_draws=0,
        foreground_fraction=0.0,
        foreground_class="heart",
    )
    assert cfg["normalization"] == dict(scale=0.02, offset=0.0)
    split = read_json(INDEX / "scan_split.json")
    assert canonical_hash(split) == SPLIT_SHA
    assert {k: len(v) for k, v in split.items()} == dict(train=47, test=13)
    assert len(set(split["train"] + split["test"])) == 60
    plan = read_json(INDEX / "plan.json")
    spec, digest = plan["spec"], plan["digest"]
    assert canonical_hash(spec) == digest
    assert spec["settings"]["filter"] == "ram_lak"
    check = read_json(INDEX / "verification.json")
    assert check["source"] == digest and (check["cycles"], check["views_per_phase"]) == (16, 60)
    assert check["seconds"] == 20 and check["noise"]["model"] == "NC_PG_1" and check["grain_scans"] == 60
    rows = read_jsonl(INDEX / "train.jsonl")
    assert [r["case_id"] for r in rows] == split["train"]
    for row in rows:
        cid = row["case_id"]
        assert row["shape"] == [10, 300, 288, 288] and row["split"] == "train"
        assert spec["cases"][row["series"]]["case_id"] == cid
        assert spec["cases"][row["series"]]["split"] == "train"
        assert len(row["pitch_zyx_mm"]) == 3 and all(0 < v < 1 for v in row["pitch_zyx_mm"])
        folder = DATA / "b2nd" / cid
        row["b2nd"] = str(folder)  # Support relocating a verified dataset.
        assert b2nd.check_case(folder, row, digest) == row["sha256"]
    assert cfg["pipeline"] == "nnunet" and cfg["b2nd_policy"] == "chunks" and cfg["no_validation"]
    assert tuple(map(tuple, cfg["stage2_patches"])) == PATCHES and cfg["draws"][1] == STEPS
    assert cfg["seed"] == 2026 and cfg["min_valid_fraction"] == 0.5
    cfg.update(world_size=1, open_cases=16, prefetch=3)
    return dict(train=rows, split=split, digest=digest), cfg


def pooled(row, key):
    a = b2nd.open_array(row["b2nd"], row, key)
    parts = []
    for z in range(0, 300, 32):
        block = torch.from_numpy(a[:, z : z + 32, :, :])
        assert torch.isfinite(block).all()
        parts.append(context_volume(block))
    return torch.cat(parts, dim=1)


def prepare():
    index, cfg = source()
    LOW.mkdir(exist_ok=True)
    meta = dict(data=index["digest"], factor=list(FACTOR), files={})
    # Reuse only a complete, matching scan already checked by this run.
    if (LOW / "partial.json").exists():
        prior = read_json(LOW / "partial.json")
        assert prior["data"] == meta["data"] and prior["factor"] == meta["factor"]
        assert set(prior["files"]) <= set(index["split"]["train"])
        meta = prior
    initial = time.monotonic()
    stamps = {}
    for i, row in enumerate(index["train"], 1):
        cid = row["case_id"]
        stamps[cid] = stamp(row)
        path = LOW / (cid + ".npy")
        if cid in meta["files"] and path.exists() and sha256(path) == meta["files"][cid]:
            continue
        assert b2nd.check_case(Path(row["b2nd"]), row, index["digest"], True) == row["sha256"]
        assert stamp(row) == stamps[cid]
        low = torch.cat([pooled(row, k) for k in ("cbct", "prior")], dim=0).numpy() / np.float32(0.02)
        assert low.shape == (11, 38, 72, 72) and np.isfinite(low).all()
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.save(f, low, allow_pickle=False)
        tmp.replace(path)
        np.testing.assert_array_equal(np.load(path, allow_pickle=False), low)
        meta["files"][cid] = sha256(path)
        atomic_json(LOW / "partial.json", meta)
        print(time.strftime("%F %T"), i, row["series"], round(time.monotonic() - initial, 1), flush=True)
    atomic_json(LOW / "index.json", meta)
    atomic_json(OUT / "preflight/cache_stamps.json", stamps)
    atomic_json(
        OUT / "preflight/data.json",
        dict(
            train=47,
            heldout=13,
            train_arrays_verified=188,
            digest=index["digest"],
            snapshot=sha256(SNAPSHOT),
            context=sha256(LOW / "index.json"),
            shape=[11, 38, 72, 72],
        ),
    )


if __name__ == "__main__":
    (OUT / "preflight").mkdir(parents=True, exist_ok=True)
    with (OUT / "preflight/data.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (OUT / "preflight/data.pid").write_text(str(os.getpid()))
        prepare()
