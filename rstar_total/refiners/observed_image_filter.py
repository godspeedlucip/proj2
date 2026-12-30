"""Image-only nearest-neighbor correction directions, using physical intensities.

Directions are additive, have replicated boundaries and never depend on a
label, ROI, acquisition projection, or a reference phase image unavailable at
inference. The edge scale is fixed before validation.
"""

import torch

DIRECTION_NAMES = ("linear_z", "linear_xy", "linear_phase", "edge_z", "edge_xy", "edge_phase")
EDGE_SIGMA = 0.003


def _axis_directions(x, axis):
    n = x.shape[axis]
    if n == 1:
        return torch.zeros_like(x), torch.zeros_like(x)
    low = torch.cat((x.narrow(axis, 0, 1), x.narrow(axis, 0, n - 1)), dim=axis) - x
    high = torch.cat((x.narrow(axis, 1, n - 1), x.narrow(axis, n - 1, 1)), dim=axis) - x
    linear = 0.25 * (low + high)
    edge = 0.25 * (
        low * torch.exp(-((low / EDGE_SIGMA) ** 2)) + high * torch.exp(-((high / EDGE_SIGMA) ** 2))
    )
    return linear, edge


def image_filter_directions(x):
    if x.ndim != 4 or min(x.shape) < 1 or x.dtype != torch.float32:
        raise ValueError("Need physical float32 [T,Z,Y,X]")
    z, ez = _axis_directions(x, 1)
    y, ey = _axis_directions(x, 2)
    xx, ex = _axis_directions(x, 3)
    t, et = _axis_directions(x, 0)
    return z, 0.5 * (y + xx), t, ez, 0.5 * (ey + ex), et


@torch.no_grad()
def apply_image_filter(pred, weights, *, device="cuda", slab=8):
    """Single simultaneous local correction; source is immutable across slabs."""
    import numpy as np

    w = np.asarray(weights, dtype=np.float64)
    if (
        pred.ndim != 4
        or pred.dtype != np.float32
        or w.shape != (len(DIRECTION_NAMES),)
        or not np.isfinite(w).all()
        or (np.abs(w) > 0.75).any()
        or not isinstance(slab, int)
        or slab < 1
    ):
        raise ValueError("Invalid image filter protocol")
    if not w.any():
        return pred.copy()
    out = np.empty_like(pred)
    nz = pred.shape[1]
    for z in range(0, nz, slab):
        end = min(nz, z + slab)
        lo = max(0, z - 1)
        hi = min(nz, end + 1)
        x = torch.as_tensor(pred[:, lo:hi], device=device)
        dirs = image_filter_directions(x)
        delta = sum(float(a) * b[:, z - lo : end - lo] for a, b in zip(w, dirs) if a != 0)
        q = x[:, z - lo : end - lo] + delta
        if not torch.isfinite(q).all():
            raise FloatingPointError("Nonfinite filtered image")
        out[:, z:end] = q.cpu().numpy()
    return out


MULTISCALE_NAMES = ("edge_z_1", "edge_xy_1", "edge_phase_1", "edge_z_2", "edge_xy_2", "edge_phase_2")


def _edge_at(x, axis, radius):
    if radius == 1:
        return _axis_directions(x, axis)[1]
    n = x.shape[axis]
    pos = torch.arange(n, device=x.device)
    low = x.index_select(axis, (pos - radius).clamp(0, n - 1)) - x
    high = x.index_select(axis, (pos + radius).clamp(0, n - 1)) - x
    return 0.25 * (
        low * torch.exp(-((low / EDGE_SIGMA) ** 2)) + high * torch.exp(-((high / EDGE_SIGMA) ** 2))
    )


def multiscale_names(radii=(1, 2)):
    if (
        not radii
        or any(type(r) is not int or not 1 <= r <= 4 for r in radii)
        or len(set(radii)) != len(radii)
    ):
        raise ValueError("Invalid fixed image filter radii")
    return tuple(f"edge_{axis}_{r}" for r in radii for axis in ("z", "xy", "phase"))


def multiscale_edge_directions(x, *, radii=(1, 2)):
    if x.ndim != 4 or min(x.shape) < 1 or x.dtype != torch.float32:
        raise ValueError("Need physical float32 [T,Z,Y,X]")
    multiscale_names(radii)
    d = []
    for r in radii:
        d.extend((_edge_at(x, 1, r), 0.5 * (_edge_at(x, 2, r) + _edge_at(x, 3, r)), _edge_at(x, 0, r)))
    return tuple(d)


@torch.no_grad()
def apply_multiscale_edge_filter(pred, weights, *, radii=(1, 2), device="cuda", slab=8):
    """Convex edge-aware correction; total nonnegative weight <=2."""
    import numpy as np

    w = np.asarray(weights, dtype=np.float64)
    names = multiscale_names(radii)
    halo = max(radii)
    if (
        pred.ndim != 4
        or pred.dtype != np.float32
        or w.shape != (len(names),)
        or not np.isfinite(w).all()
        or (w < 0).any()
        or w.sum() > 2 + 1e-8
        or not isinstance(slab, int)
        or slab < 1
    ):
        raise ValueError("Invalid convex image filter protocol")
    if not w.any():
        return pred.copy()
    out = np.empty_like(pred)
    nz = pred.shape[1]
    for z in range(0, nz, slab):
        end = min(nz, z + slab)
        lo = max(0, z - halo)
        hi = min(nz, end + halo)
        x = torch.as_tensor(pred[:, lo:hi], device=device)
        dirs = multiscale_edge_directions(x, radii=radii)
        delta = sum(float(a) * b[:, z - lo : end - lo] for a, b in zip(w, dirs) if a != 0)
        q = x[:, z - lo : end - lo] + delta
        if not torch.isfinite(q).all():
            raise FloatingPointError("Nonfinite filtered image")
        out[:, z:end] = q.cpu().numpy()
    return out


GUIDE_SIGMA = 0.006
GUIDE_KERNEL = (3, 5, 5)


def guided_temporal_directions(x, guide, *, radii=(2, 3, 4)):
    """Use low-pass observed sparse phase images to preserve true temporal edges."""
    from torch.nn import functional as F

    if (
        x.ndim != 4
        or min(x.shape) < 1
        or x.dtype != torch.float32
        or guide.shape != x.shape
        or guide.dtype != torch.float32
    ):
        raise ValueError("Need matching physical observed phase images")
    multiscale_names(radii)
    k = tuple(min(a, 2 * ((b - 1) // 2) + 1) for a, b in zip(GUIDE_KERNEL, x.shape[1:]))
    g = F.avg_pool3d(
        guide[:, None], k, stride=1, padding=tuple(a // 2 for a in k), count_include_pad=False
    )[:, 0]
    pos = torch.arange(len(x), device=x.device)
    result = []
    for r in radii:
        i = (pos - r).clamp(0, len(x) - 1)
        j = (pos + r).clamp(0, len(x) - 1)
        d0 = x[i] - x
        d1 = x[j] - x
        g0 = g[i] - g
        g1 = g[j] - g
        result.append(
            0.25
            * (
                d0 * torch.exp(-((d0 / EDGE_SIGMA) ** 2) - ((g0 / GUIDE_SIGMA) ** 2))
                + d1 * torch.exp(-((d1 / EDGE_SIGMA) ** 2) - ((g1 / GUIDE_SIGMA) ** 2))
            )
        )
    return tuple(result)


def residual_recalibration_directions(base, parent, alpha):
    """Exact linear amplitude/phase-filter directions of an existing residual.

    Invert the known noncyclic phase filter only on the additive residual;
    the parent reconstruction itself is not phase filtered or deconvolved.
    """
    import math

    if (
        base.ndim != 4
        or base.shape != parent.shape
        or base.dtype != torch.float32
        or parent.dtype != torch.float32
        or not math.isfinite(alpha)
        or not 0 <= alpha < 0.95
    ):
        raise ValueError("Invalid residual filter inversion")
    t = len(base)
    x = base - parent
    idx = torch.arange(t, device=base.device)
    K = torch.eye(t, device=base.device, dtype=torch.float32) * (-0.5)
    K.index_put_(
        (idx, (idx - 1).clamp(0, t - 1)), torch.full((t,), 0.25, device=base.device), accumulate=True
    )
    K.index_put_(
        (idx, (idx + 1).clamp(0, t - 1)), torch.full((t,), 0.25, device=base.device), accumulate=True
    )
    A = torch.eye(t, device=base.device, dtype=torch.float32) + alpha * K
    M = K @ torch.linalg.inv(A)
    d = (M @ x.reshape(t, -1)).reshape_as(x)
    return x, d
