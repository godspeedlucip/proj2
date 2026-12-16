"""Li Table 3 and Eq. 9. Sampling and coordinate conventions are explicit."""

import torch
from torch import Tensor


def predict_field(views, *, encode, reverse, lookup, decode, shape, mask_id) -> Tensor:
    """Sample DVF indices conditioned on the views, then decode the selected codes."""
    z = encode(views)
    device = z.device if isinstance(z, Tensor) else None
    initial = torch.full(shape, mask_id, dtype=torch.long, device=device)
    indices = reverse(z, initial)
    if indices.shape != initial.shape or indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("expected integer DVF indices on the requested latent grid")
    if ((indices == mask_id) | (indices < 0)).any():
        raise ValueError("reverse sampling left masked or invalid DVF indices")
    return decode(lookup(indices))


def deform(ct: Tensor, grid: Tensor, f: Tensor, *, sample) -> Tensor:
    """Sample the reference CT. The grid and field must share axes and units."""
    if grid.shape != f.shape:
        raise ValueError("grid and displacement field must have matching coordinates")
    return sample(ct, grid + f)
