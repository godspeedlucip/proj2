"""Images are ZYX tensors; affine maps XYZ voxel indices to world coordinates."""
from dataclasses import dataclass, field, replace
from typing import Any

import torch
from torch import Tensor

SOURCE_KINDS = {"synthetic_contract", "simulated_ct", "official_sample", "real_projection"}


@dataclass
class SampleMeta:
    sample_id: str
    subject_id: str
    acquisition_id: str = "unknown"
    split: str = "train"
    source_kind: str = "synthetic_contract"
    k: int = 12
    axis_order: str = "ZYX"
    spacing_xyz: list[float] | None = None
    affine: list[list[float]] | None = None
    spatial_unit: str | None = None
    intensity_unit: str | None = None
    intensity_scale: float | None = None
    target_phase: float | None = None
    par_times: list[float] | None = None
    array_path: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class Batch:
    spar: Tensor
    fdk: Tensor
    target: Tensor | None
    coronary_mask: Tensor | None
    valid_mask: Tensor | None
    meta: list[SampleMeta]

    def to(self, device):
        return replace(self, **{n: getattr(self, n).to(device) if getattr(self, n) is not None else None
                               for n in ("spar", "fdk", "target", "coronary_mask", "valid_mask")})


def validate_batch(batch: Batch, *, k: int, purpose: str, require_roi: bool) -> None:
    sid = ",".join(m.sample_id for m in batch.meta) or "unknown_sample"
    def fail(message):
        raise ValueError(f"{sid}: {message}")
    if purpose not in {"train", "val", "infer"}: fail("unknown purpose")
    if batch.spar.ndim != 5 or batch.spar.shape[1] != k: fail("SPAR shape/K mismatch")
    b, _, z, y, x = batch.spar.shape
    if min(b, z, y, x) < 1: fail("empty shape")
    if len(batch.meta) != b: fail("metadata batch size mismatch")
    if any(m.source_kind not in SOURCE_KINDS for m in batch.meta): fail("unknown source_kind")
    if purpose != "infer" and batch.target is None: fail("target is required")
    if require_roi and batch.coronary_mask is None: fail("coronary ROI is required")
    expected = (b, 1, z, y, x)
    for name in ("spar", "fdk", "target", "coronary_mask", "valid_mask"):
        value = getattr(batch, name)
        if value is None: continue
        if name != "spar" and tuple(value.shape) != expected: fail(f"{name} shape mismatch")
        if not torch.isfinite(value).all(): fail(f"{name} contains nonfinite values")
        if name.endswith("mask") and not ((value == 0) | (value == 1)).all(): fail(f"{name} must be binary")
    if batch.valid_mask is not None and (batch.valid_mask.flatten(1).sum(1) == 0).any():
        fail("empty valid region")
    residual = (batch.fdk - batch.spar.sum(1, keepdim=True)).flatten(1).norm(dim=1)
    denom = batch.fdk.flatten(1).norm(dim=1).clamp_min(1e-8)
    if (residual / denom > 1e-5).any(): fail("FDK must equal the PAR sum")
