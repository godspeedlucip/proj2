import torch
from torch import Tensor
from .warp import pull_warp


def integrate_svf(velocity: Tensor, steps: int = 7) -> Tensor:
    if velocity.ndim != 6 or velocity.shape[2] != 3 or steps < 0 or not isinstance(steps, int):
        raise ValueError("expected BK3ZYX SVF and nonnegative integer steps")
    b, k, _, z, y, x = velocity.shape
    active = velocity.new_tensor([x > 1, y > 1, z > 1]).view(1, 3, 1, 1, 1)
    u = velocity.reshape(b*k, 3, z, y, x) * active / (2**steps)
    for _ in range(steps):
        u = u + pull_warp(u, u)
    return u.reshape(b, k, 3, z, y, x)
