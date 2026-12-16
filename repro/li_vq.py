"""Vector quantization for a supplied projection or DVF codebook (Li, Eqs. 2–3)."""

import torch
from torch import Tensor


def nearest(z: Tensor, book: Tensor) -> tuple[Tensor, Tensor]:
    """Match rows of z to codebook rows, retaining gradients for selected codes."""
    if z.ndim != 2 or book.ndim != 2 or z.shape[1] != book.shape[1] or not book.numel():
        raise ValueError("expected row vectors and a nonempty codebook of the same width")
    with torch.no_grad():
        distances = torch.cdist(z, book, compute_mode="donot_use_mm_for_euclid_dist")
        indices = distances.argmin(dim=1)
    return indices, book[indices]


def vq_terms(
    x: Tensor, x_hat: Tensor, z: Tensor, q: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return reconstruction, codebook and commitment terms before weighting."""
    if x.shape != x_hat.shape or z.shape != q.shape:
        raise ValueError("reconstruction and quantization must preserve their input shapes")
    reconstruction = (x - x_hat).square().sum()
    codebook = (z.detach() - q).square().sum()
    commitment = (q.detach() - z).square().sum()
    return reconstruction, codebook, commitment
