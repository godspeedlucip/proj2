from __future__ import annotations

from dataclasses import asdict

import torch

from rstar4d.training.checkpoint import atomic_save
from rstar4d.utils.seed import restore_rng, rng_state

from .host import Ablation


def motion_identity(adapter):
    return {"source": adapter.source, "revision": adapter.revision, "field_kind": adapter.field_kind,
            "integration_steps": adapter.integration_steps, "input_protocol": asdict(adapter.protocol)}


def save_motion(path, adapter, parent, optimizer, *, epoch, data_split, run_protocol):
    fingerprint = parent.provenance.get("sha256")
    if not fingerprint:
        raise ValueError("Checkpoint requires a fingerprinted parent")
    atomic_save(path, {"schema_version": 1, "kind": "rstar_marvel_training",
                       "motion": adapter.state_dict(), "motion_identity": motion_identity(adapter),
                       "parent_sha256": fingerprint, "ablation": asdict(parent.ablation),
                       "optimizer": optimizer.state_dict(), "epoch": epoch, "rng": rng_state(),
                       "data_split": data_split, "run_protocol": run_protocol})


def load_motion(path):
    value = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(value, dict) or value.get("schema_version") != 1 or value.get("kind") != "rstar_marvel_training":
        raise ValueError("Expected a versioned RSTAR–MARVEL training checkpoint")
    required = {"motion", "motion_identity", "parent_sha256", "ablation", "optimizer", "epoch", "rng",
                "data_split", "run_protocol"}
    if not required.issubset(value):
        raise ValueError("Incomplete MARVEL training checkpoint")
    Ablation(**value["ablation"])
    return value


def validate_motion_parent(value, parent):
    if value["parent_sha256"] != parent.provenance.get("sha256"):
        raise ValueError("Checkpoint parent fingerprint differs")
    if value["ablation"] != asdict(parent.ablation):
        raise ValueError("Checkpoint ablation combination differs")


def restore_motion(value, adapter, parent, *, optimizer=None, data_split=None, run_protocol=None):
    validate_motion_parent(value, parent)
    if value["motion_identity"] != motion_identity(adapter):
        raise ValueError("Checkpoint motion source or input protocol differs")
    if optimizer is not None and (value["data_split"] != data_split or value["run_protocol"] != run_protocol):
        raise ValueError("Resume data split or run protocol differs")
    adapter.load_state_dict(value["motion"], strict=True)
    if optimizer is not None:
        optimizer.load_state_dict(value["optimizer"])
        restore_rng(value["rng"])
    return value["epoch"]
