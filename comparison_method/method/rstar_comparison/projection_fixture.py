"""Generate synthetic planning and supervision inputs for projection-method smoke tests.

Only RSTAR case metadata and measured-projection metadata are inspected. The
volumes, labels and motions are procedural. They are not scientific benchmarks.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
import torch

from rstar4d.data.contracts import read_manifest, validate_split
from rstar4d.utils.io import atomic_jsonl, sha256
from .acquisition import ProjectionCase
from .deep_samoco import motion_warp


def ellipsoids(shape, seed):
    rng = np.random.default_rng(seed)
    z, y, x = np.meshgrid(*[np.linspace(-1, 1, n) for n in shape], indexing="ij")
    labels = np.zeros(shape, dtype=np.int64)
    organ = np.zeros(shape, dtype=np.float32)
    body = (z / .84) ** 2 + (y / .68) ** 2 + (x / .72) ** 2 < 1
    organ[body] = .012
    centers = ((-.35,-.22,-.23),(-.34,.2,.23),(.02,.17,-.29),(.1,-.23,.25),
               (.39,-.21,.15),(.41,.25,-.18))
    for index, point in enumerate(centers):
        pz, py, px = np.asarray(point) + rng.normal(0, .03, 3)
        region = ((z - pz) / .24) ** 2 + ((y - py) / .2) ** 2 + ((x - px) / .2) ** 2 < 1
        organ[region] = .014 + .002 * (index + 1)
        labels[region] = index + 1
    return organ, labels


def record(case, path, kind, acquisition):
    return {"case_id": case.row["case_id"], "animal_id": case.row["animal_id"],
            "acquisition_id": acquisition, "role": kind, "path": path.name, "sha256": sha256(path)}


def distinct_files_for_split(case, name, seed, out):
    shape = case.output_shape_zyx
    planning, labels = ellipsoids(shape, seed)
    spacing = case.geometry["voxel_spacing_zyx_mm"]
    center = case.geometry["center_zyx_mm"]
    phases = len(case.phase_labels)
    sampling = float(spacing[2])
    shift = torch.linspace(-sampling, sampling, phases)
    fields = torch.zeros(phases, phases, 3, *shape, dtype=torch.float32)
    fields[:, :, 2] = (shift[None, :] - shift[:, None])[:, :, None, None, None]

    if name in ("train", "val"):
        reference = torch.as_tensor(planning)[None, None]
        sequence = [motion_warp(reference, fields[index, phases // 2][None], spacing)[0, 0]
                    for index in range(phases)]
        path = out / f"motion_{seed}.h5"
        with h5py.File(path, "x") as f:
            f.attrs["animal_id"] = str(case.row["animal_id"])
            f.attrs["spacing_zyx_mm"], f.attrs["center_zyx_mm"] = spacing, center
            f.attrs["source"] = "independent procedural smoke anatomy"
            f.create_dataset("volumes_mu", data=torch.stack(sequence).numpy(), compression="gzip")
            f.create_dataset("dvf_mm_zyx", data=fields.numpy(), compression="gzip")
        yield "samoco-supervision", record(case, path, "motion_supervision", f"synthetic-motion-{seed}")
        if name == "train":
            # A known synthetic train pair with independent shape, motion, and
            # registration labels. Approximated sparse CBCT for the smoke fixture.
            target = torch.roll(torch.from_numpy(planning), shifts=1, dims=-1).numpy()
            target_labels = np.roll(labels, 1, axis=-1)
            noise = np.random.default_rng(seed + 357).normal(0, .001, size=shape)
            sparse = np.clip(target + noise, 0, None).astype(np.float32)
            path = out / f"wutrans_training_{seed}.npz"
            np.savez_compressed(path, planning_mu_zyx=planning, sparse_mu_zyx=sparse,
                                reference_mu_zyx=target, planning_labels_zyx=labels,
                                target_labels_zyx=target_labels)
            yield "wutrans-supervision", record(case, path, "registration_training", f"synthetic-reg-{seed}")
    else:
        exact_prior_id = f"procedural-planning-4d-{seed}"
        xyz = fields[:, phases // 2].index_select(1, torch.tensor([2, 1, 0])).movedim(1, -1)
        path = out / f"precise_prior_{seed}.npz"
        np.savez_compressed(path, reference_mu_zyx=planning, mean_dvf_mm_xyz=xyz.numpy(),
                            phase_labels=np.asarray(case.phase_labels), source_id=exact_prior_id,
                            voxel_spacing_zyx_mm=spacing, center_zyx_mm=center, bone_mask_zyx=labels >= 5)
        yield "4d-precise-planning", record(case, path, "planning", exact_prior_id)
        path = out / f"wutrans_prior_{seed}.npz"
        np.savez_compressed(path, volume_mu_zyx=planning, voxel_spacing_zyx_mm=spacing, center_zyx_mm=center)
        yield "wutrans-planning", record(case, path, "planning", f"procedural-planning-3d-{seed}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--fit-shape", nargs=3, type=int, default=(8, 16, 16))
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    rows = read_manifest(args.manifest)
    split = validate_split(rows, args.split)
    if any(not str(row["animal_id"]).startswith("synthetic_") for row in rows):
        raise ValueError("This command only prepares procedural inputs for the synthetic RSTAR fixture")
    partitions = {animal: name for name, animals in split.items() for animal in animals}
    out = Path(args.out).resolve()
    out.mkdir(parents=True)
    archives = {}
    for seed, row in enumerate(sorted(rows, key=lambda r: r["case_id"]), 5180):
        case = ProjectionCase.from_manifest(args.manifest, row["case_id"], args.fit_shape)
        for name, item in distinct_files_for_split(case, partitions[str(row["animal_id"])], seed, out):
            archives.setdefault(name, []).append(item)
    for name, items in sorted(archives.items()):
        atomic_jsonl(out / f"{name}.jsonl", items)
        print(f"{name}: {len(items)} procedural inputs", flush=True)


if __name__ == "__main__":
    main()

