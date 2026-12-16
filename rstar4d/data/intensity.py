"""One affine map for µ in mm^-1, shared by RSTAR training, inference and FDA."""
import math

import numpy as np
import torch


def normalized(mu, norm, device="cpu"):
    """Convert physical data once. Never modify a memory-mapped volume in place."""
    offset, scale = float(norm["offset"]), float(norm["scale"])
    if not math.isfinite(offset) or not math.isfinite(scale) or scale <= 0:
        raise ValueError("Expected a finite offset and positive finite normalization scale")
    x = torch.as_tensor(np.array(mu, dtype=np.float32, copy=True, order="C"), device=device)
    return x.add_(offset).div_(scale)


def phase_prior_tensor(phase, prior, norm, device="cpu"):
    """TZYX + ZYX -> two channels. The identical prior is shared over T."""
    if phase.ndim != 4 or phase.shape[1:] != prior.shape:
        raise ValueError("Expected matching TZYX CBCT and ZYX prior")
    cbct = normalized(phase, norm, device)
    return torch.stack((cbct, normalized(prior, norm, device).expand_as(cbct)))


def physical_mu(network_output, norm):
    return network_output * norm["scale"] - norm["offset"]
