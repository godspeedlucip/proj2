"""Smoothed isotropic TV and the exact transpose of physical differences."""
import numpy as np


def is_numpy(x):
    return isinstance(x, np.ndarray)


def _zeros(x):
    if is_numpy(x):
        return np.zeros_like(x)
    import torch
    return torch.zeros_like(x)


def _sqrt(x):
    return np.sqrt(x) if is_numpy(x) else x.sqrt()


def _sum64(x):
    if is_numpy(x):
        return np.sum(x, dtype=np.float64)
    import torch
    return x.sum(dtype=torch.float64)


def tv_value_grad(x, spacing, epsilon, *, slab=None, gradient=True, subtract=None):
    """Return TV and gradient, with a forward-Z halo and zero normal boundary.

    Input may be a floating NumPy array or a PyTorch tensor. Sum in float64;
    the differences and gradient have the input precision.
    """
    if (x.ndim != 3 or not all(x.shape) or len(spacing) != 3
            or min(spacing) <= 0 or not np.isfinite(spacing).all()
            or not np.isfinite(epsilon) or epsilon <= 0):
        raise ValueError("TV needs a nonempty ZYX array, positive spacing and epsilon")
    if subtract is not None and subtract.shape != x.shape:
        raise ValueError("TV difference requires equal shapes")
    if slab is not None and slab < 1:
        raise ValueError("TV slab must be positive")
    slab = slab or x.shape[0]
    dz, dy, dx = spacing
    grad = _zeros(x) if gradient else None
    value = 0.
    for begin in range(0, x.shape[0], slab):
        end = min(begin + slab, x.shape[0])
        zstop = min(end, x.shape[0] - 1)
        count = zstop - begin
        tile = x[begin:min(end + 1, x.shape[0])]
        if subtract is not None:
            tile = tile - subtract[begin:min(end + 1, x.shape[0])]
        center = tile[:end-begin]
        qz, qy, qx = (_zeros(center) for _ in range(3))
        qz[:count] = (tile[1:count+1] - tile[:count]) / dz
        qy[:, :-1] = (center[:, 1:] - center[:, :-1]) / dy
        qx[:, :, :-1] = (center[:, :, 1:] - center[:, :, :-1]) / dx
        square = qz*qz + qy*qy + qx*qx
        den = _sqrt(square + epsilon*epsilon)
        # Algebraically sqrt(square+epsilon²)-epsilon, stable near zero.
        value = value + _sum64(square / (den + epsilon))
        if gradient:
            qz /= den * dz
            qy /= den * dy
            qx /= den * dx
            ga = grad[begin:end]
            ga -= qz
            ga -= qy
            ga -= qx
            grad[begin+1:zstop+1] += qz[:count]
            ga[:, 1:] += qy[:, :-1]
            ga[:, :, 1:] += qx[:, :, :-1]
    return float(value), grad
