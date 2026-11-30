from __future__ import annotations

import argparse
from dataclasses import asdict
import importlib
import json
from pathlib import Path
import random

import numpy as np
import torch

from rstar4d.utils.seed import seed_all

from .bridge import Grid
from .cache import CachedCase, _json, prepare_case
from .checkpoint import load_motion, restore_motion, save_motion, validate_motion_parent
from .host import Ablation, load_parent, sha256
from .infer import diagnostic_routes, infer_case
from .official import InputProtocol, MotionAdapter, independent_mpnet, verify_fixture


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _motion(spec, base, device):
    protocol_settings = dict(spec["input"])
    if "model_grid" in protocol_settings:
        protocol_settings["model_grid"] = Grid(**protocol_settings["model_grid"])
    protocol = InputProtocol(**protocol_settings)
    if spec["kind"] == "independent":
        adapter = independent_mpnet(spec.get("options", {}), protocol)
    elif spec["kind"] == "author_adapter":
        module, loader = spec["factory"].split(":", maxsplit=1)
        network = getattr(importlib.import_module(module), loader)(**spec.get("options", {}))
        adapter = MotionAdapter(network, protocol, spec["source"], revision=spec["revision"],
                                field_kind=spec["field_kind"], integration_steps=spec.get("integration_steps"))
    else:
        raise ValueError("Choose independent or author_adapter for the motion source")
    if spec.get("weights"):
        path = base / spec["weights"]
        before = sha256(path)
        state = torch.load(path, map_location="cpu", weights_only=True)
        if adapter.source == "independent_marvel" and state.get("format_version") == 1:
            if state["config"]["training"]["stage"] != 2:
                raise ValueError("Independent MARVEL weights must be Stage II")
            state = state["model"]
        adapter.network.load_state_dict(state, strict=True)
        if sha256(path) != before:
            raise RuntimeError("Motion weights changed while loading")
        adapter.revision = f"{adapter.revision or adapter.source}@sha256:{before}"
    return adapter.to(device)


def _predict(args, config, base):
    case = CachedCase(args.cache)
    saved, checkpoint_hash = None, None
    if args.checkpoint:
        checkpoint_hash = sha256(args.checkpoint)
        saved = load_motion(args.checkpoint)
        if sha256(args.checkpoint) != checkpoint_hash:
            raise RuntimeError("Motion checkpoint changed while loading")
    switches = Ablation(**(saved["ablation"] if saved else config.get("ablation", {})))
    parent = load_parent(base / config["parent"], ablation=switches, device=args.device,
                         intensity_domain=case.metadata["intensity_domain"])
    adapter = None if args.static else _motion(config["motion"], base, args.device)
    if saved:
        if adapter is None:
            validate_motion_parent(saved, parent)
        else:
            restore_motion(saved, adapter, parent)
    options = dict(config.get("inference", {}))
    prediction, prior, valid, report = infer_case(parent, case, adapter, **options)
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=False)
    np.save(root / "prediction.npy", prediction.numpy())
    np.save(root / "prior.npy", prior.numpy())
    if valid is not None:
        np.save(root / "supported.npy", valid.numpy())
    if args.diagnostics:
        if adapter is None:
            raise ValueError("A–D diagnostics require dynamic priors")
        np.savez(root / "pida_routes.npz", **{key: value.numpy() for key, value in
                 diagnostic_routes(parent, case, prior, **options).items()})
    _json(root / "prediction.json", {**report, "case_id": case.metadata["case_id"],
                                     "cache_sha256": sha256(case.metadata_path),
                                     "motion_checkpoint_sha256": checkpoint_hash,
                                     "motion_source": None if adapter is None else adapter.source,
                                     "motion_revision": None if adapter is None else adapter.revision,
                                     "ablation": asdict(switches), "inference": options})


def _dataset(base, rows, parent, *, engineering_fixture):
    split = {}
    loaded = {}
    owner = {}
    cases = set()
    for key in ("train", "validation", "test"):
        split[key], loaded[key] = [], []
        for row in rows.get(key, []):
            case = CachedCase(base / row["cache"])
            animal = case.metadata["animal_id"]
            identity = case.metadata["case_id"]
            if identity in cases or owner.setdefault(animal, key) != key:
                raise ValueError("Each case is unique and animal IDs must stay in one split")
            if parent.provenance.get("intensity_domain") not in (None, case.metadata["intensity_domain"]):
                raise ValueError("Training cache and parent intensity domains disagree")
            cases.add(identity)
            snapshot = {"case_id": identity, "animal_id": animal, "cache_sha256": sha256(case.metadata_path)}
            target, roi = None, None
            if key != "test":
                target, roi = (base / row[name] for name in ("target", "roi"))
                snapshot.update(target_sha256=sha256(target), roi_sha256=sha256(roi))
            split[key].append(snapshot)
            loaded[key].append((case, target, roi))
    if not loaded["train"] or not loaded["validation"]:
        raise ValueError("Training and validation sets must both contain labeled animals")
    source = parent.provenance.get("data_snapshot") or {}
    if not engineering_fixture:
        parent_cases = source.get("cases") if isinstance(source, dict) else None
        parent_split = source.get("split") if isinstance(source, dict) else None
        if (not parent_cases or any(not row.get("animal_id") for row in parent_cases)
                or not isinstance(parent_split, dict) or not parent_split.get("train")
                or any(not isinstance(parent_split.get(name), list) for name in ("train", "val"))):
            raise ValueError("Parent checkpoint needs animal-level training and validation provenance")
        parent_animals = {str(animal) for name in ("train", "val") for animal in parent_split[name]}
        held_out = {row["animal_id"] for key in ("validation", "test") for row in split[key]}
        if parent_animals & held_out:
            raise ValueError("Parent checkpoint already saw at least one held-out animal")
        if not loaded["test"]:
            raise ValueError("Formal comparison needs an independent test set")
    return split, loaded


def _train(args, config, base):
    from .train import losses, train_step

    settings = config["training"]
    seed_all(settings["seed"], deterministic=args.device == "cpu", threads=settings.get("threads", 2))
    parent = load_parent(base / config["parent"], ablation=Ablation(**config.get("ablation", {})),
                         device=args.device)
    adapter = _motion(config["motion"], base, args.device)
    optimizer = torch.optim.Adam([p for p in adapter.parameters() if p.requires_grad], lr=settings["learning_rate"])
    fixtures = args.engineering_fixture
    if not fixtures and adapter.source == "independent_marvel":
        raise ValueError("Formal MARVEL training requires integration evidence from the author's sample")
    if not fixtures:
        verify_fixture(adapter, base / config["motion"]["fixture"])
    split, data = _dataset(base, _read(base / config["dataset"]), parent, engineering_fixture=fixtures)
    schedule = settings["schedule"]
    if len(schedule) == 0 or any(entry["epochs"] < 1 for entry in schedule):
        raise ValueError("Training schedule requires positive epoch counts")
    protocol = {"training": settings, "engineering_fixture": fixtures}
    root = Path(args.output)
    if args.resume:
        root.mkdir(parents=True, exist_ok=True)
        completed_epoch = restore_motion(load_motion(args.resume), adapter, parent, optimizer=optimizer,
                                         data_split=split, run_protocol=protocol)
    else:
        root.mkdir(parents=True, exist_ok=False)
        completed_epoch = 0
    final_loss = settings.get("final_loss", {"kind": "public_code"})
    final_loss = {**final_loss, "normalization_scale": parent.normalization["scale"],
                  "normalization_offset": parent.normalization["offset"]}
    epoch = 0
    best_path = root / "best.json"
    best = _read(best_path).get("validation_loss", float("inf")) if best_path.exists() else float("inf")
    for phase in schedule:
        weights = {key: phase[key] for key in ("prior_weight", "final_weight", "smooth_weight")}
        weights["final_loss"] = final_loss
        for _ in range(phase["epochs"]):
            epoch += 1
            if epoch <= completed_epoch:
                continue
            order = list(data["train"])
            random.shuffle(order)
            updates = []
            for index, (case, target, roi) in enumerate(order):
                metrics = train_step(adapter, parent, case, np.load(target, mmap_mode="c"),
                                     np.load(roi, mmap_mode="c"), optimizer,
                                     audit=(index == 0 and epoch == completed_epoch + 1), **weights)
                updates.append({"case_id": case.metadata["case_id"], **metrics})
            adapter.eval()
            parent.eval()
            with torch.no_grad():
                validation = [float(losses(adapter, parent, case, np.load(target, mmap_mode="c"),
                                           np.load(roi, mmap_mode="c"), **weights)[0])
                              for case, target, roi in data["validation"]]
            validation_loss = float(np.mean(validation))
            if not np.isfinite(validation_loss):
                raise FloatingPointError("Nonfinite validation loss")
            record = {"epoch": epoch, "validation_loss": validation_loss, "updates": updates}
            _json(root / f"epoch_{epoch:04d}.json", record)
            save_motion(root / "last.pt", adapter, parent, optimizer, epoch=epoch, data_split=split,
                        run_protocol=protocol)
            # Select only after the final stage, when all candidates use the same validation objective.
            if phase is schedule[-1] and validation_loss < best:
                best = validation_loss
                save_motion(root / "best.pt", adapter, parent, optimizer, epoch=epoch, data_split=split,
                            run_protocol=protocol)
                _json(best_path, record)


def main():
    parser = argparse.ArgumentParser(description="RSTAR–MARVEL motion compensation")
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare")
    prepare.add_argument("manifest")
    prepare.add_argument("output")
    prepare.add_argument("--audit", action="store_true")
    for command in ("train", "infer", "verify-author"):
        child = sub.add_parser(command)
        child.add_argument("config")
        child.add_argument("--device", default="cpu")
        if command != "verify-author":
            child.add_argument("output")
        if command == "train":
            child.add_argument("--resume")
            child.add_argument("--engineering-fixture", action="store_true")
        if command == "infer":
            child.add_argument("--cache", required=True)
            child.add_argument("--checkpoint")
            child.add_argument("--static", action="store_true")
            child.add_argument("--diagnostics", action="store_true")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare_case(args.manifest, args.output, audit=args.audit)
        return
    config, base = _read(args.config), Path(args.config).resolve().parent
    if args.command == "train":
        _train(args, config, base)
    elif args.command == "infer":
        _predict(args, config, base)
    else:
        adapter = _motion(config["motion"], base, args.device)
        print(json.dumps(verify_fixture(adapter, base / config["motion"]["fixture"]), indent=2))


if __name__ == "__main__":
    main()
