"""Shared paired-CT handling for standalone image-domain baselines."""
import contextlib
import math
from itertools import product

import h5py
import numpy as np
import torch

from rstar4d.inference.sliding_window import gaussian_weight, starts
from rstar4d.training.losses import masked_ssim


def hu_transfer(intensity):
    """Return the multiplier and intercept from network units to HU."""
    normalization = intensity["normalization"]
    domain = intensity["intensity_domain"]
    if domain == "hu":
        return normalization["scale"], -normalization["offset"]
    water = intensity["mu_water"]
    if domain not in ("mu", "calibrated_mu") or water is None or not math.isfinite(water) or water <= 0:
        raise ValueError("STAM loss requires HU data or attenuation data with a positive mu_water")
    factor = 1000 / water
    return normalization["scale"] * factor, -normalization["offset"] * factor - 1000


def image_loss(method, prediction, target, valid, intensity):
    if prediction.shape != target.shape or valid.shape != target.shape:
        raise ValueError("Prediction, target and valid mask must share a shape")
    prediction, target = prediction.float(), target.float()
    error = (prediction - target).masked_select(valid)
    if error.numel() == 0:
        raise ValueError("The selected batch has no valid voxels")
    mae = error.abs().mean()
    if method == "mbst":
        return mae
    if method != "stam":
        raise ValueError(f"Unknown baseline: {method}")
    multiplier, intercept = hu_transfer(intensity)
    rmse = torch.linalg.vector_norm(error) / (error.numel() ** 0.5)
    pixels = (mae + rmse) * multiplier
    if min(prediction.shape[-2:]) < 11:
        return pixels
    prediction_hu = (prediction * multiplier + intercept).reshape(-1, 1, *prediction.shape[-2:])
    target_hu = (target * multiplier + intercept).reshape_as(prediction_hu)
    ssim, count = masked_ssim(
        prediction_hu, target_hu, valid.reshape_as(prediction_hu), data_range=3000, require_xy=True,
    )
    return pixels + (100 * (1 - ssim) if count else 0)


def pad_plane(array, tile, mask=False):
    pads = [(0, 0)] * (array.ndim - 2)
    pads += [(0, max(0, tile - length)) for length in array.shape[-2:]]
    return np.pad(array, pads, mode="constant" if mask else "edge")


def sample_case(row, rng, tile, method, normalization):
    """Draw one valid axial patch, shared across phases for STAM."""
    with h5py.File(row["path"], "r") as handle:
        phases, depth, height, width = handle["cbct"].shape
        for _ in range(64):
            z = int(rng.integers(depth))
            y = int(rng.integers(max(0, height - tile) + 1))
            x = int(rng.integers(max(0, width - tile) + 1))
            phase = slice(None)
            if method == "mbst":
                index = int(rng.integers(phases))
                phase = slice(index, index + 1)
            region = (z, slice(y, y + tile), slice(x, x + tile))
            selection = (phase, *region)
            mask = pad_plane(np.asarray(handle["valid_mask"][selection], dtype=bool), tile, mask=True)
            if not mask.any():
                continue
            cbct = pad_plane(np.asarray(handle["cbct"][selection], dtype=np.float32), tile)
            target = pad_plane(np.asarray(handle["target"][selection], dtype=np.float32), tile)
            scale, offset = normalization["scale"], normalization["offset"]
            prior = None
            if method == "stam":
                image = pad_plane(np.asarray(handle["prior"][region], dtype=np.float32), tile)
                prior = (image[None] + offset) / scale
            return (cbct + offset) / scale, prior, (target + offset) / scale, mask
    raise ValueError(f"No valid patch found for case {row['case_id']}")


def tensors(samples, device):
    cbct, prior, target, valid = zip(*samples)
    return (
        torch.from_numpy(np.stack(cbct)).to(device),
        None if prior[0] is None else torch.from_numpy(np.stack(prior)).to(device),
        torch.from_numpy(np.stack(target)).to(device),
        torch.from_numpy(np.stack(valid)).to(device),
    )


def precision(device, amp):
    device = torch.device(device)
    if amp:
        return torch.autocast(device.type, dtype=torch.bfloat16)
    return contextlib.nullcontext()


@torch.inference_mode()
def reconstruct_plane(model, cbct, prior, tile, overlap, device, phase_batch=None, amp=False):
    """Predict an axial [T,Y,X] group on overlapping tiles."""
    if cbct.ndim != 3 or (prior is not None and cbct.shape[-2:] != prior.shape):
        raise ValueError("Expected T,Y,X CBCT with a matching Y,X prior")
    if phase_batch is not None and phase_batch < 1:
        raise ValueError("phase_batch must be positive")
    device = torch.device(device)
    phases, height, width = cbct.shape
    step = phases if phase_batch is None else phase_batch
    weights = gaussian_weight((1, tile, tile))[0]
    prediction = np.zeros_like(cbct, dtype=np.float32)
    coverage = np.zeros((height, width), dtype=np.float32)
    positions = [starts(size, tile, overlap, 1) for size in (height, width)]
    for y, x in product(*positions):
        region = (slice(y, y + tile), slice(x, x + tile))
        patch = pad_plane(cbct[(slice(None), *region)], tile)
        py, px = min(tile, height - y), min(tile, width - x)
        local = (slice(None), slice(py), slice(px))
        prior_tensor = None
        if prior is not None:
            prior_tensor = torch.from_numpy(pad_plane(prior[region], tile))[None, None].to(device)
        weight = weights[:py, :px]
        for start in range(0, phases, step):
            selected = slice(start, start + step)
            image = torch.from_numpy(patch[selected])[None].to(device)
            with precision(device, amp):
                output = model(image, prior_tensor)
            if not torch.isfinite(output).all():
                raise FloatingPointError("The model produced nonfinite voxels")
            values = output[0].float().cpu().numpy()
            prediction[(selected, *region)] += values[local] * weight
        coverage[region] += weight
    if np.any(coverage <= 0):
        raise RuntimeError("Tiled inference did not cover the input")
    return prediction / coverage[None]

