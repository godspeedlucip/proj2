import torch
from torch import Tensor
from torch.nn import functional as F


def index_grid(shape, *, device, dtype):
    z, y, x = torch.meshgrid(*(torch.arange(n, device=device, dtype=dtype) for n in shape), indexing="ij")
    return torch.stack((x, y, z), dim=-1)


def normalize_grid(grid: Tensor, shape) -> Tensor:
    return torch.stack([grid[..., axis] * (2.0/(n-1)) - 1 if n > 1 else grid[..., axis]*0
                        for axis, n in enumerate(reversed(shape))], dim=-1)


def pull_warp(image: Tensor, displacement: Tensor) -> Tensor:
    """Sample image at x+u(x); u channels are voxel dx,dy,dz."""
    if image.ndim != 5 or displacement.shape != (image.shape[0], 3, *image.shape[2:]):
        raise ValueError("pull_warp expects BCHWD image and B3HWD displacement with matching spatial shape")
    if image.device != displacement.device or image.dtype != displacement.dtype:
        raise ValueError("image and displacement must have the same device/dtype")
    shape = image.shape[2:]
    grid = index_grid(shape, device=image.device, dtype=image.dtype)[None] + displacement.movedim(1, -1)
    return F.grid_sample(image, normalize_grid(grid, shape), mode="bilinear", padding_mode="border", align_corners=True)
