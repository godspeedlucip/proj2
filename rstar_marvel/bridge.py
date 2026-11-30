from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class Grid:
    """Voxel-center affine mapping array ZYX indices to scanner-coordinate ZYX millimeters."""

    shape: tuple[int, int, int]
    affine: tuple[tuple[float, ...], ...]

    def __post_init__(self):
        affine = np.asarray(self.affine, dtype=float)
        if len(self.shape) != 3 or any(int(n) != n or n < 1 for n in self.shape):
            raise ValueError("Grid must have three positive dimensions")
        if affine.shape != (4, 4) or not np.isfinite(affine).all() or (
            not np.array_equal(affine[3], [0, 0, 0, 1]) or np.linalg.matrix_rank(affine[:3, :3]) != 3
        ):
            raise ValueError("Grid requires an invertible voxel-center affine")
        object.__setattr__(self, "shape", tuple(int(n) for n in self.shape))
        object.__setattr__(self, "affine", tuple(tuple(float(v) for v in row) for row in affine))

    @classmethod
    def diagonal(cls, shape, spacing_mm, origin_mm=(0., 0., 0.)):
        if len(spacing_mm) != 3 or any(step <= 0 for step in spacing_mm):
            raise ValueError("Grid spacing must be positive in ZYX order")
        affine = np.eye(4)
        affine[:3, :3] = np.diag(spacing_mm)
        affine[:3, 3] = origin_mm
        return cls(shape, affine)

    def subgrid(self, slices):
        starts = [part.indices(size)[0] for part, size in zip(slices, self.shape)]
        lengths = [len(range(*part.indices(size))) for part, size in zip(slices, self.shape)]
        affine = np.array(self.affine)
        affine[:3, 3] += affine[:3, :3] @ starts
        return Grid(lengths, affine)


@dataclass(frozen=True)
class PullField:
    """Target-to-source displacement sampled on grid, in scanner millimeters [3,Z,Y,X]."""

    displacement_mm: torch.Tensor
    grid: Grid

    def __post_init__(self):
        if self.displacement_mm.shape != (3, *self.grid.shape) or not self.displacement_mm.is_floating_point():
            raise ValueError("Pull displacement must have floating shape [3,Z,Y,X]")

    @classmethod
    def from_voxel_xyz(cls, displacement, grid):
        matrix = displacement.new_tensor(grid.affine)[:3, :3]
        return cls(torch.einsum("ij,jzyx->izyx", matrix, displacement.flip(0)), grid)


def indices(grid, like):
    vectors = [torch.arange(n, device=like.device, dtype=like.dtype) for n in grid.shape]
    return torch.stack(torch.meshgrid(*vectors, indexing="ij"), dim=-1)


def _transform(points, affine, like):
    matrix = like.new_tensor(affine)
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def _supported(points, shape):
    upper = points.new_tensor(shape) - 1
    return ((points >= -1e-5) & (points <= upper + 1e-5)).all(dim=-1)


def sample(values, points, padding_mode="zeros"):
    """Sample a CZYX tensor at ZYX voxel indices, including singleton dimensions."""
    size = points.new_tensor(values.shape[-3:])
    normalized = ((points + .5) * (2 / size) - 1).flip(-1)
    return F.grid_sample(values[None], normalized[None], mode="bilinear",
                         padding_mode=padding_mode, align_corners=False)[0]


def _warp(volume, source_grid, field, target_grid=None, *, difference=False):
    target = source_grid if target_grid is None else target_grid
    if tuple(volume.shape) != source_grid.shape:
        raise ValueError("Source volume and grid disagree")
    voxel = indices(target, volume)
    source_affine = np.asarray(source_grid.affine)
    if target == source_grid:
        source_indices = voxel
    else:
        source_indices = _transform(voxel, np.linalg.solve(source_affine, target.affine), volume)
    displacement = field.displacement_mm.to(volume)
    if field.grid == target:
        delta = displacement.movedim(0, -1)
        field_supported = torch.ones(target.shape, dtype=torch.bool, device=volume.device)
    else:
        field_indices = _transform(voxel, np.linalg.solve(field.grid.affine, target.affine), volume)
        delta = sample(displacement, field_indices).movedim(0, -1)
        field_supported = _supported(field_indices, field.grid.shape)
        delta = torch.where(field_supported[..., None], delta, 0)
    displaced = source_indices + delta @ volume.new_tensor(np.linalg.inv(source_affine[:3, :3])).T
    warped = sample(volume[None], displaced)[0]
    if difference:
        # Matching interpolation paths cancel roundoff at identity and keep the motion gradient.
        warped = warped - sample(volume[None], source_indices)[0]
    elif target == source_grid:
        warped = torch.where(field_supported, warped, volume)
    return warped, field_supported & _supported(displaced, source_grid.shape)


def warp(volume, source_grid, field, target_grid=None):
    return _warp(volume, source_grid, field, target_grid)


def compose_prior(full_fdk, contributions, pull_maps, grid, calibration, *, region=None):
    """Warp raw contributions, retain the uncompensated remainder, then calibrate."""
    if len(contributions) != len(pull_maps) or not len(pull_maps) or tuple(full_fdk.shape) != grid.shape:
        raise ValueError("Full FDK, nonempty matched contributions and fields are required")
    target_grid = grid if region is None else grid.subgrid(region)
    raw = full_fdk if region is None else full_fdk[region]
    valid = torch.ones_like(raw, dtype=torch.bool)
    for contribution, field in zip(contributions, pull_maps):
        values = torch.as_tensor(contribution, device=raw.device, dtype=raw.dtype)
        difference, supported = _warp(values, grid, field, target_grid, difference=True)
        raw = raw + difference
        valid &= supported
    return calibration(raw), valid
