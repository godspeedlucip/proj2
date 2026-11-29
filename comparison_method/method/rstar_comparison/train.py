"""Fit and validate the reproduced baselines on an RSTAR animal split."""
from collections import defaultdict
from pathlib import Path
import json
import os

import numpy as np
import torch

from rstar4d.data.contracts import snapshot, validate_manifest, validate_split
from rstar4d.utils.io import canonical_hash, sha256

from .core import hu_transfer, image_loss, precision, sample_case, tensors


def create_model(method, sam_checkpoint=None):
    if method == "stam":
        from .stam import STAM

        return STAM(sam_checkpoint=sam_checkpoint)
    if method == "mbst":
        from .mbst import MBST

        return MBST()
    raise ValueError(f"Unknown baseline: {method}")


def data_split(manifest, split_file, need_target):
    rows = validate_manifest(manifest, require_target=need_target, full=False)
    rows.sort(key=lambda row: row["case_id"])
    split = validate_split(rows, split_file)
    reject_duplicate_inputs(rows, split)
    return rows, snapshot(rows, split)


def reject_duplicate_inputs(rows, split):
    by_animal = {animal: partition for partition, animals in split.items() for animal in animals}
    seen = {}
    for row in rows:
        partition = by_animal[str(row["animal_id"])]
        fingerprints = [("prepared volume", row["sha256"]), ("projections", row.get("projections_sha256"))]
        metadata = row["metadata"]
        source = metadata["source_hashes"]
        if source and set(source) == {str(label) for label in metadata["phase_labels"]}:
            fingerprints.append(("source phase sequence", canonical_hash(source)))
        for label, checksum in fingerprints:
            if checksum is None:
                continue
            previous = seen.setdefault((label, checksum), partition)
            if previous != partition:
                raise ValueError(f"Duplicate {label} crosses the {previous} and {partition} partitions")



def split_rows(rows, split, name):
    animals = set(split[name])
    selected = [row for row in rows if str(row["animal_id"]) in animals]
    missing = animals.difference(str(row["animal_id"]) for row in selected)
    if not selected or missing:
        raise ValueError(f"Incomplete {name} split, missing animals: {sorted(missing)}")
    return selected


def intensity_contract(row):
    metadata = row["metadata"]
    return {key: metadata.get(key) for key in ("normalization", "intensity_domain", "calibration_application", "mu_water")}


def group_by_animal(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[str(row["animal_id"])].append(row)
    return dict(sorted(grouped.items()))


@torch.inference_mode()
def validation_mae(model, rows, params, contract, device):
    model.eval()
    rng = np.random.default_rng(params["seed"] + 1)
    animal_means = []
    for cases in group_by_animal(rows).values():
        case_means = []
        for row in cases:
            values = []
            for _ in range(params["val_draws"]):
                patch = sample_case(row, rng, params["tile"], params["method"], contract["normalization"])
                cbct, prior, target, mask = tensors([patch], device)
                with precision(device, params["amp"]):
                    pred = model(cbct, prior)
                error = (pred.float() - target).abs().masked_select(mask).mean()
                values.append(float(error))
            case_means.append(float(np.mean(values)))
        animal_means.append(float(np.mean(case_means)))
    return float(np.mean(animal_means)) * contract["normalization"]["scale"]


def save_checkpoint(path, payload):
    partial = path.with_suffix(".partial")
    torch.save(payload, partial)
    os.replace(partial, path)


def load_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("version") != 1:
        raise ValueError("Unrecognized comparison checkpoint format")
    return checkpoint


def restore_best(last, path):
    """Recover a best checkpoint if interrupted after saving last.pt."""
    best_step, best_score = last["best_step"], last["best_validation_mae"]
    contract_keys = ("version", "params", "cohort", "intensity", "sam_sha256")
    if path.is_file():
        best = load_checkpoint(path)
        if any(best[key] != last[key] for key in contract_keys):
            raise ValueError("Best checkpoint does not belong to this run")
        if best["step"] == best_step and best["validation_mae"] == best_score:
            return best_step, best_score
        if best["step"] >= best_step:
            raise ValueError("Best checkpoint is inconsistent with last.pt")
    if best_step != last["step"] or best_score != last["validation_mae"]:
        raise ValueError("The best checkpoint is missing and cannot be rebuilt from last.pt")
    keys = (*contract_keys, "step", "model", "validation_mae")
    save_checkpoint(path, {key: last[key] for key in keys})
    return best_step, best_score


def step_learning_rate(initial_lr, decay_every, step):
    reductions = 0 if decay_every is None else (step - 1) // decay_every
    return initial_lr * 0.5 ** reductions


def choose_device(args):
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use --device cpu for a CPU run.")
    if args.amp and (device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        raise ValueError("--amp requires a CUDA device with bfloat16 support")
    return device


def train(args):
    device = choose_device(args)
    method = args.method
    if method == "stam" and not args.resume and not args.sam_checkpoint:
        raise ValueError("New STAM training requires --sam-checkpoint (SAM ViT-B).")
    if (method == "mbst" or args.resume) and args.sam_checkpoint:
        raise ValueError("--sam-checkpoint applies to a new STAM training run")
    tile = args.tile or (64 if method == "mbst" else 128)
    batch = args.batch_size or (16 if method == "mbst" else 1)
    if method == "stam" and (batch != 1 or tile < 16 or tile % 16):
        raise ValueError("STAM requires batch_size=1 and tile divisible by 16")
    if method == "mbst" and tile != 64:
        raise ValueError("Use the MBST paper's 64-pixel training patches")
    rows, cohort = data_split(args.manifest, args.split, need_target=True)
    train_rows = split_rows(rows, cohort["split"], "train")
    val_rows = split_rows(rows, cohort["split"], "val")
    split_rows(rows, cohort["split"], "test")
    contract = intensity_contract(rows[0])
    if any(intensity_contract(row) != contract for row in rows):
        raise ValueError("All cases must share the intensity contract and mu_water")
    epoch_draws = sum(row["shape"][1] for row in train_rows)
    decay_every = 10 * epoch_draws if method == "stam" else None
    steps = args.steps or (50 * epoch_draws if method == "stam" else 120_000)
    if method == "stam":
        hu_transfer(contract)
    run = Path(args.run_dir).resolve()
    last, best = run / "last.pt", run / "best.pt"
    params = {
        "method": method, "tile": tile, "batch_size": batch, "seed": args.seed,
        "lr": args.lr, "decay_every": decay_every, "amp": args.amp,
        "val_draws": args.val_draws, "validate_every": args.validate_every,
    }
    if args.resume:
        state = load_checkpoint(last)
        if state["params"] != params or state["cohort"] != cohort or state["intensity"] != contract:
            raise ValueError("Resume requires the original hyperparameters, cohort and intensity contract")
    else:
        run.mkdir(parents=True)
        state = None

    torch.manual_seed(args.seed)
    model = create_model(method, args.sam_checkpoint).to(device)
    optimizer = torch.optim.Adam(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=args.lr, betas=(0.9, 0.99) if method == "mbst" else (0.9, 0.999),
    )
    step = 0
    best_step, best_score = 0, float("inf")
    sam_fingerprint = sha256(args.sam_checkpoint) if args.sam_checkpoint else None
    if state is not None:
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["cpu_rng"])
        if device.type == "cuda" and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        step = state["step"]
        sam_fingerprint = state["sam_sha256"]
        best_step, best_score = restore_best(state, best)
        del state
        if step >= steps:
            print(json.dumps({"status": "already complete", "step": step}))
            return

    cases = list(group_by_animal(train_rows).values())
    for step in range(step + 1, steps + 1):
        model.train()
        lr = step_learning_rate(args.lr, decay_every, step)
        for group in optimizer.param_groups:
            group["lr"] = lr
        rng = np.random.default_rng(args.seed + 2 + step)
        patches = []
        for _ in range(batch):
            selections = cases[int(rng.integers(len(cases)))]
            row = selections[int(rng.integers(len(selections)))]
            patches.append(sample_case(row, rng, tile, method, contract["normalization"]))
        cbct, prior, target, mask = tensors(patches, device)
        optimizer.zero_grad(set_to_none=True)
        with precision(device, args.amp):
            prediction = model(cbct, prior)
        loss = image_loss(method, prediction, target, mask, contract)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Training loss became nonfinite at step {step}")
        loss.backward()
        optimizer.step()
        if step % args.validate_every and step != steps:
            continue
        score = validation_mae(model, val_rows, params, contract, device)
        if not np.isfinite(score):
            raise FloatingPointError(f"Validation MAE became nonfinite at step {step}")
        print(json.dumps({"method": method, "step": step, "train_loss": float(loss.detach()),
                          "lr": lr, "validation_mae": score}), flush=True)
        checkpoint = {
            "version": 1, "params": params, "cohort": cohort, "intensity": contract,
            "step": step, "sam_sha256": sam_fingerprint, "model": model.state_dict(),
            "validation_mae": score,
        }
        improved = score < best_score
        if improved:
            best_step, best_score = step, score
        save_checkpoint(last, {
            **checkpoint, "best_step": best_step, "best_validation_mae": best_score,
            "optimizer": optimizer.state_dict(), "cpu_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        })
        if improved:
            save_checkpoint(best, checkpoint)

