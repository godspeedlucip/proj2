"""Fit and export projection-based 4D CBCT methods alongside RSTAR."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from importlib import import_module
import json
import os
from pathlib import Path

import h5py
import numpy as np
import torch

from rstar4d.data.contracts import read_manifest, validate_split
from rstar4d.utils.io import atomic_json, atomic_jsonl, canonical_hash, read_json, read_jsonl, resolve, safe_id, sha256

from .acquisition import ProjectionCase


_METHODS = {
    "tg-field": ("gaussian", "TGFieldConfig", "fit_tg_field", "fast"),
    "pmf-stgr": ("gaussian", "PMFSTGRConfig", "fit_pmf_stgr", "fast"),
    "volmovis": ("volmovis", "VolMoVisConfig", "fit_volmovis", "smoke"),
    "pmf-stinr": ("pmf_dreme", "PMFSTINRConfig", "fit_pmf_stinr", "smoke"),
    "dreme": ("pmf_dreme", "DREMEConfig", "fit_dreme", "smoke"),
    "deep-samoco": ("deep_samoco", "SAMoCoConfig", "fit_deep_samoco", "smoke"),
    "4d-precise": ("precise4d", "Precise4DConfig", "fit_precise4d", "smoke"),
    "wutrans": ("wutrans", "WUTransConfig", "fit_wutrans", "smoke"),
}


def _load_method(name, preset, parameters):
    module, config_type, fit, smoke_method = _METHODS[name]
    module = import_module("." + module, __package__)
    config_class = getattr(module, config_type)
    config = config_class() if preset == "paper" else getattr(config_class, smoke_method)()
    if parameters:
        overrides = read_json(parameters)
        if not isinstance(overrides, dict):
            raise ValueError("Parameters must be a JSON object")
        config = replace(config, **overrides)
    return module, config, getattr(module, fit)


def _archives(manifest):
    path = Path(manifest).resolve()
    indexed = {}
    for record in read_jsonl(path):
        case_id = safe_id(record["case_id"])
        if case_id in indexed:
            raise ValueError(f"Duplicate archive case {case_id}")
        indexed[case_id] = {**record, "path": resolve(record["path"], path.parent)}
    if not indexed:
        raise ValueError(f"No records in {manifest}")
    return indexed


def checked_archive(record, case, role):
    if record["case_id"] != case.row["case_id"] or str(record["animal_id"]) != str(case.row["animal_id"]):
        raise ValueError("Archive must match the declared acquisition animal and case")
    if record.get("role") != role:
        raise ValueError(f"Archive record needs role={role!r}")
    acquisition_id = str(record.get("acquisition_id", "")).strip()
    if not acquisition_id or acquisition_id == case.row["case_id"]:
        raise ValueError("Supply an independent acquisition ID for the planning / supervision scan")
    path = Path(record["path"])
    digest = sha256(path)
    if digest != record.get("sha256"):
        raise ValueError("Archive SHA-256 mismatch")
    known = {case.row["sha256"], case.row["projections_sha256"]} | set(
        str(x) for x in case.metadata.get("source_hashes", {}).values()
    )
    supplied_sources = {str(x) for x in record.get("source_sha256s", [])}
    if digest in known or not known.isdisjoint(supplied_sources):
        raise ValueError("The current test reconstruction or projection archive is not an independent planning scan")
    return path


def _check_distinct_partitions(rows, split):
    ownership = {animal: name for name, animals in split.items() for animal in animals}
    seen = {}
    for row in rows:
        partition = ownership[str(row["animal_id"])]
        for kind in ("sha256", "projections_sha256"):
            checksum = row.get(kind)
            if checksum is not None and seen.setdefault((kind, checksum), partition) != partition:
                raise ValueError("Identical prepared files or projection files cross data partitions")


def _partition_rows(rows, split_map, name, chosen=()):
    ids = set(split_map[name])
    available = {row["case_id"]: row for row in rows if str(row["animal_id"]) in ids}
    selected = list(chosen) if chosen else sorted(available)
    if not selected or not set(selected).issubset(available) or len(set(selected)) != len(selected):
        raise ValueError(f"Requested cases must be unique and present in the {name} partition")
    if chosen and set(selected) != set(available):
        print(f"Exporting a subset of {name}; the RSTAR evaluator expects its full case set.", flush=True)
    return [available[case_id] for case_id in selected]


def _planning_prior(method, module, case, records):
    record = records.get(case.row["case_id"])
    if record is None:
        raise ValueError(f"No independent pCT declared for {case.row['case_id']}")
    path = checked_archive(record, case, "planning")
    if method == "4d-precise":
        prior = module.PrecisePrior.from_npz(path)
        if prior.source_id != record["acquisition_id"]:
            raise ValueError("Planning provenance disagrees with the prior NPZ")
    else:
        with np.load(path, allow_pickle=False) as data:
            prior = module.WUTransPrior(
                data["volume_mu_zyx"], str(record["animal_id"]), record["acquisition_id"],
                spacing_zyx_mm=tuple(data["voxel_spacing_zyx_mm"]),
                center_zyx_mm=tuple(data["center_zyx_mm"]),
            )
    return prior


def _fraction_groups(path):
    manifest = Path(path).resolve()
    grouped = {}
    for row in read_jsonl(manifest):
        case_id = safe_id(row["case_id"])
        ids = row["fit_case_ids"]
        if case_id in grouped or not isinstance(ids, list) or not ids or len(set(ids)) != len(ids):
            raise ValueError("Each evaluation case needs distinct and nonempty earlier fitting fractions")
        grouped[case_id] = (resolve(row["manifest"], manifest.parent), ids)
    return grouped


def _earlier_cases(case, fractions, fit_shape):
    case_id = case.row["case_id"]
    if case_id not in fractions:
        raise ValueError(f"Missing earlier fractions for held-out case {case_id}")
    manifest, ids = fractions[case_id]
    results, digests = [], {case.row["projections_sha256"]}
    for fit_id in ids:
        scan = ProjectionCase.from_manifest(manifest, fit_id, fit_shape)
        digest = scan.row["projections_sha256"]
        if (fit_id == case_id or digest in digests or
                str(scan.row["animal_id"]) != str(case.row["animal_id"])):
            raise ValueError("4D-Precise fitting fractions must be distinct earlier scans from the same subject")
        digests.add(digest)
        results.append(scan)
    return results


def _samoco_training(module, manifest, rows, split, files, fit_shape):
    partitions = []
    used = set()
    for partition in ("train", "val"):
        supervision = []
        for row in _partition_rows(rows, split, partition):
            case = ProjectionCase.from_manifest(manifest, row["case_id"], fit_shape)
            if row["case_id"] not in files:
                raise ValueError(f"Missing SAMoCo training CT and DVFs for {row['case_id']}")
            record = files[row["case_id"]]
            path = checked_archive(record, case, "motion_supervision")
            if record["sha256"] in used:
                raise ValueError("The same motion supervision was assigned to multiple prepared cases")
            used.add(record["sha256"])
            supervision.append(module.SAMoCoSupervision(case, path))
        partitions.append(supervision)
    return partitions


def _wutrans_training(module, files, split, config, device):
    entries = []
    train_ids = set(split["train"])
    digests = set()
    for item in files.values():
        animal = str(item.get("animal_id", ""))
        if item.get("role") != "registration_training" or animal not in train_ids:
            raise ValueError("WUTrans registration labels must all come from the training animals")
        path = Path(item["path"])
        digest = sha256(path)
        if digest != item["sha256"] or digest in digests:
            raise ValueError("WUTrans registration archive has a bad or duplicate SHA-256")
        digests.add(digest)
        with np.load(path, allow_pickle=False) as data:
            array_keys = ("planning_mu_zyx", "sparse_mu_zyx", "reference_mu_zyx",
                          "planning_labels_zyx", "target_labels_zyx")
            arrays = [data[key] for key in array_keys]
            count = arrays[1].shape[0] if arrays[1].ndim == 4 else 1
            if any(value.ndim not in (3, 4) or (value.ndim == 4 and len(value) != count)
                   for value in arrays):
                raise ValueError("Registration training data needs ZYX or matching phase-by-ZYX arrays")
            for phase in range(count):
                sample = [value[phase] if value.ndim == 4 else value for value in arrays]
                entries.append(module.WUTransTrainingPair(animal, *sample))
    return module.train_wutrans(entries, config, device)


def export_case(out, case, method, render):
    """Write an atomic [T,Z,Y,X] RSTAR prediction without reading test labels."""
    folder = Path(out) / case.row["case_id"]
    folder.mkdir()
    path = folder / "prediction.h5"
    temporary = path.with_suffix(".partial")
    t, (z, y, x) = len(case.phase_labels), case.evaluation_shape_zyx
    with h5py.File(temporary, "x") as output:
        store = output.create_dataset("prediction", (t, z, y, x), dtype=np.float32,
                                      chunks=(1, 1, min(y, 128), min(x, 128)), compression="gzip", compression_opts=1)
        for index, label in enumerate(case.phase_labels):
            with torch.inference_mode():
                attenuation = case.to_evaluation_grid(render(label))
            if tuple(attenuation.shape) != case.evaluation_shape_zyx or not torch.isfinite(attenuation).all():
                raise ValueError(f"Invalid output grid or values in phase {label}")
            store[index] = attenuation.detach().cpu().numpy()
        output.attrs["metadata_json"] = json.dumps({
            **case.metadata,
            "inference": {"method": method, "raw_view_sha256": case.row["projections_sha256"],
                          "fit_grid": case.geometry},
        }, ensure_ascii=False, allow_nan=False)
    os.replace(temporary, path)
    return {
        "animal_id": case.row["animal_id"], "case_id": case.row["case_id"], "method": method,
        "path": path.relative_to(out).as_posix(), "sha256": sha256(path),
        "source_sha256": case.row["sha256"], "projection_sha256": case.row["projections_sha256"],
        "source_metadata_hash": canonical_hash(case.metadata),
    }


def run(args):
    module, config, fit = _load_method(args.method, args.preset, args.parameters)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Selected CUDA device is unavailable")
    rows = read_manifest(args.manifest)
    split = validate_split(rows, args.split)
    _check_distinct_partitions(rows, split)
    selected = _partition_rows(rows, split, args.split_name, args.case_id)
    needs_prior = args.method in ("4d-precise", "wutrans")
    if bool(args.planning) != needs_prior:
        raise ValueError("--planning is required for 4d-precise and wutrans and stores independent planning CT")
    plans = _archives(args.planning) if needs_prior else {}
    if args.fitting_fractions and args.method != "4d-precise":
        raise ValueError("--fitting-fractions is for 4D-Precise only")
    fraction_groups = _fraction_groups(args.fitting_fractions) if args.fitting_fractions else None
    if args.supervision and args.method not in ("deep-samoco", "wutrans"):
        raise ValueError("--supervision is for Deep SAMoCo DVFs or WUTrans registration training")
    if args.weights and args.method not in ("deep-samoco", "wutrans"):
        raise ValueError("--weights is for already trained Deep SAMoCo or WUTrans networks")
    if args.save_case_weights and args.method in ("deep-samoco", "wutrans"):
        raise ValueError("Deep SAMoCo and WUTrans save cohort weights once for the full run")
    if args.method in ("deep-samoco", "wutrans") and bool(args.supervision) == bool(args.weights):
        raise ValueError("Provide exactly one of --supervision or --weights")

    out = Path(args.out).resolve()
    out.mkdir(parents=True)
    trained = None
    test_animals = {str(row["animal_id"]) for row in selected}
    if args.method == "deep-samoco":
        if args.weights:
            state = torch.load(args.weights, map_location="cpu", weights_only=True)
            if test_animals.intersection(state["fitting_animals"]):
                raise ValueError("Deep SAMoCo weights used a requested held-out animal")
            config = module.SAMoCoConfig(**state["parameters"])
            trained = module.DeepSAMoCo(config).to(device)
            trained.load_state_dict(state["model"], strict=True)
        else:
            train, val = _samoco_training(module, args.manifest, rows, split, _archives(args.supervision), args.fit_shape)
            if test_animals.intersection(set(split["train"]) | set(split["val"])):
                raise ValueError("Deep SAMoCo must be evaluated on held-out animals")
            trained = fit(train, val, config, device)
    elif args.method == "wutrans":
        if test_animals.intersection(set(split["train"])):
            raise ValueError("WUTrans registration must be evaluated on held-out animals")
        trained = (module.load_wutrans_checkpoint(args.weights, device=device) if args.weights
                   else _wutrans_training(module, _archives(args.supervision), split, config, device))

    if trained is not None and args.weights is None:
        if args.method == "deep-samoco":
            state = {
                "parameters": asdict(config), "model": trained.state_dict(),
                "fitting_animals": split["train"] + split["val"], "history": trained.history,
            }
        else:
            state = trained.checkpoint()
        torch.save(state, out / "model.pt")
    atomic_json(out / "run.json", {
        "method": args.method,
        "preset": "checkpoint" if args.weights and args.method == "deep-samoco" else args.preset,
        "parameters": asdict(config),
        "cohort_checkpoint_sha256": sha256(args.weights) if args.weights else None,
        "cohort_parameters": asdict(trained.config) if trained is not None else None,
        "split_name": args.split_name, "split_sha256": sha256(args.split),
        "scope": {
            "deep-samoco": "apply pretrained motion correction",
            "4d-precise": "fit from earlier treatment fractions" if fraction_groups else "offline fit from case projections",
            "wutrans": "fit sparse NGJO from case projections, apply separately trained registration",
        }.get(args.method, "fit from case projections"),
        "cases": [row["case_id"] for row in selected],
    })

    results = []
    for row in selected:
        case = ProjectionCase.from_manifest(args.manifest, row["case_id"], args.fit_shape)
        label = row["case_id"]
        provenance = {}
        print(f"{args.method} starting {label} with {len(case)} projections / grid {case.output_shape_zyx}", flush=True)
        if args.method == "deep-samoco":
            model = trained
            physics = module.SAMoCoPhysics(case, device)

            def render_phase(phase):
                return model.render_phase(case, phase, physics)

        elif args.method in ("4d-precise", "wutrans"):
            prior = _planning_prior(args.method, module, case, plans)
            provenance["planning"] = {key: plans[label][key] for key in ("acquisition_id", "sha256")}
            if args.method == "4d-precise":
                if fraction_groups:
                    fitting = _earlier_cases(case, fraction_groups, args.fit_shape)
                    provenance["earlier_fitting_fraction_ids"] = [scan.row["case_id"] for scan in fitting]
                    provenance["earlier_fitting_projection_sha256"] = [scan.row["projections_sha256"] for scan in fitting]
                else:
                    fitting = case
                model = fit(fitting, prior, config, device)
            else:
                model = fit(case, config, device, prior=prior, trained=trained)

            def render_phase(phase):
                return model.render_phase(case, phase)

        else:
            model = fit(case, config, device)
            if args.method in ("tg-field", "pmf-stgr"):
                render_phase = model.render_phase
            else:

                def render_phase(phase):
                    return model.render_phase(case, phase)

        record = export_case(out, case, args.method, render_phase)
        results.append({**record, **provenance})
        folder = out / label
        atomic_json(folder / "training.json", getattr(model, "history", []))
        if args.save_case_weights:
            torch.save({"model": model.state_dict(), "parameters": asdict(config)}, folder / "model.pt")
        atomic_jsonl(out / "manifest.jsonl", results)
        print(f"{args.method} exported {label}: {len(case.phase_labels)} phases", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=tuple(_METHODS), required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--split-name", default="test", choices=("train", "val", "test"))
    parser.add_argument("--case-id", action="append", default=[])
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--preset", choices=("paper", "smoke"), default="paper")
    parser.add_argument("--parameters", help="JSON configuration overrides")
    parser.add_argument("--fit-shape", type=int, nargs=3, metavar=("Z", "Y", "X"))
    parser.add_argument("--planning", help="JSONL of isolated planning CT archives")
    parser.add_argument("--fitting-fractions", help="4D-Precise JSONL with independent earlier treatment scans")
    parser.add_argument("--supervision", help="JSONL of SAMoCo DVF or WUTrans registration training archives")
    parser.add_argument("--weights", help="learned SAMoCo or WUTrans training checkpoint")
    parser.add_argument("--save-case-weights", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()

