import torch
from torch import Tensor
from torch.nn import functional as F

from .warp import index_grid, normalize_grid


def _affine(value, like):
    a = torch.as_tensor(value, dtype=like.dtype, device=like.device)
    if a.shape != (4, 4) or not torch.isfinite(a).all() or abs(torch.linalg.det(a[:3, :3])) < 1e-12:
        raise ValueError("affine must be a finite nonsingular 4x4 matrix")
    if not torch.allclose(a[3], a.new_tensor([0, 0, 0, 1])):
        raise ValueError("affine must have homogeneous last row [0,0,0,1]")
    return a


def voxel_to_world_vectors(u: Tensor, affine: Tensor) -> Tensor:
    if u.ndim != 5 or u.shape[1] != 3:
        raise ValueError("vectors must be [B,3,Z,Y,X]")
    a = _affine(affine, u)
    return torch.einsum("ij,bjzyx->bizyx", a[:3, :3], u)


def resample_displacement(u: Tensor, src_affine: Tensor, dst_affine: Tensor, dst_shape: tuple[int, int, int]) -> Tensor:
    if len(dst_shape) != 3 or min(dst_shape) < 1:
        raise ValueError("invalid dst_shape")
    source, destination = _affine(src_affine, u), _affine(dst_affine, u)
    points = index_grid(dst_shape, device=u.device, dtype=u.dtype)
    transform = torch.linalg.solve(source, destination)
    source_points = torch.einsum("ij,zyxj->zyxi", transform[:3, :3], points) + transform[:3, 3]
    grid = normalize_grid(source_points, u.shape[2:])[None].expand(u.shape[0], -1, -1, -1, -1)
    sampled = F.grid_sample(u, grid, mode="bilinear", padding_mode="border", align_corners=True)
    basis = torch.linalg.solve(destination[:3, :3], source[:3, :3])
    return torch.einsum("ij,bjzyx->bizyx", basis, sampled)
