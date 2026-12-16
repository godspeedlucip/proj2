"""Metrics with explicit ROI and single-component reduction domains."""

import math

import torch
from torch import Tensor


def _errors(ref: Tensor, pred: Tensor) -> Tensor:
    if ref.shape != pred.shape or ref.numel() == 0:
        raise ValueError("expected equal, nonempty samples")
    errors = pred.double() - ref.double()
    if not torch.isfinite(errors).all():
        raise ValueError("samples within the evaluation domain must be finite")
    return errors


def roi_scores(ref: Tensor, pred: Tensor, roi: Tensor) -> dict[str, float]:
    """Wang Eqs. 15–16, including the reference peak within the selected ROI."""
    if roi.dtype != torch.bool or ref.shape != pred.shape or roi.shape != ref.shape:
        raise ValueError("reference, prediction and boolean ROI must have the same shape")
    selected = ref[roi]
    errors = _errors(selected, pred[roi])
    peak = selected.max().item()
    if peak <= 0:
        raise ValueError("PSNR requires a positive reference peak in the ROI")
    rmse = math.sqrt(errors.square().mean().item())
    psnr = math.inf if rmse == 0 else 20 * math.log10(peak / rmse)
    return {"rmse": rmse, "psnr": psnr}


def field_scores(ref: Tensor, pred: Tensor) -> dict[str, float]:
    """Li Eqs. 16–18 for one identified displacement component in common units."""
    if ref.ndim != 1 or pred.ndim != 1:
        raise ValueError("compare one 1-D component sequence at a time")
    errors = _errors(ref, pred)
    mse = errors.square().mean().item()
    return {"mae": errors.abs().mean().item(), "mse": mse, "rmse": math.sqrt(mse)}
