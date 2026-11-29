"""Write RSTAR-compatible predictions in the original image intensity units."""
import json
import os
from pathlib import Path

import h5py
import numpy as np

from rstar4d.utils.io import atomic_jsonl, canonical_hash, sha256

from .core import reconstruct_plane
from .train import choose_device, create_model, data_split, intensity_contract, load_checkpoint, split_rows


def predict(args):
    device = choose_device(args)
    state = load_checkpoint(args.checkpoint)
    method = state["params"]["method"]
    rows, cohort = data_split(args.manifest, args.split, need_target=False)
    if cohort != state["cohort"]:
        raise ValueError("Prediction requires the checkpoint's cohort and original animal split")
    selected = split_rows(rows, cohort["split"], args.split_name)
    contract = state["intensity"]
    if any(intensity_contract(row) != contract for row in selected):
        raise ValueError("Checkpoint intensity domain differs from the test data")
    tile = args.tile or state["params"]["tile"]
    if method == "mbst" and tile != 64:
        raise ValueError("Use 64-pixel tiles for MBST")
    if method == "stam" and (tile < 16 or tile % 16):
        raise ValueError("STAM requires tiles that are a multiple of 16")
    overlap = tile // 2 if args.overlap is None else args.overlap
    if not 0 <= overlap < tile:
        raise ValueError("Overlap must be nonnegative and less than tile size")
    model = create_model(method)
    model.load_state_dict(state["model"], strict=True)
    model = model.to(device).eval()
    del state
    normalization = contract["normalization"]
    scale, offset = normalization["scale"], normalization["offset"]
    out = Path(args.out).resolve()
    out.mkdir(parents=True)
    checkpoint_hash = sha256(args.checkpoint)
    records = []
    for row in selected:
        folder = out / row["case_id"]
        folder.mkdir()
        path = folder / "prediction.h5"
        partial = folder / "prediction.partial"
        with h5py.File(row["path"], "r") as source, h5py.File(partial, "w") as dest:
            t, z, h, w = source["cbct"].shape
            result = dest.create_dataset(
                "prediction", shape=(t, z, h, w), dtype=np.float32,
                chunks=(1, 1, min(h, 128), min(w, 128)), compression="gzip", compression_opts=1,
            )
            for zi in range(z):
                cbct = (source["cbct"][:, zi].astype(np.float32) + offset) / scale
                prior = None
                if method == "stam":
                    prior = (source["prior"][zi].astype(np.float32) + offset) / scale
                estimate = reconstruct_plane(
                    model, cbct, prior, tile, overlap, device,
                    phase_batch=None if method == "stam" else args.phase_batch, amp=args.amp,
                )
                result[:, zi] = estimate * scale - offset
            dest.attrs["metadata_json"] = json.dumps({
                **row["metadata"],
                "inference": {"method": method, "tile": tile, "overlap": overlap,
                              "checkpoint_sha256": checkpoint_hash, "source_sha256": row["sha256"]},
            }, ensure_ascii=False)
        os.replace(partial, path)
        records.append({
            "animal_id": row["animal_id"], "case_id": row["case_id"],
            "path": path.relative_to(out).as_posix(), "sha256": sha256(path),
            "source_sha256": row["sha256"], "source_metadata_hash": canonical_hash(row["metadata"]),
            "checkpoint_sha256": checkpoint_hash, "method": method,
        })
        print(json.dumps({"method": method, "case_id": row["case_id"], "shape": [t, z, h, w]}), flush=True)
    atomic_jsonl(out / "manifest.jsonl", records)

