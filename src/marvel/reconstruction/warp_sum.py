from torch import Tensor
from ..motion.warp import pull_warp


def reconstruct(spar: Tensor, displacement: Tensor, *, chunk_size: int | None = None) -> Tensor:
    if spar.ndim != 5 or displacement.shape != (spar.shape[0], spar.shape[1], 3, *spar.shape[2:]):
        raise ValueError("SPAR and displacement shape mismatch")
    b, k, z, y, x = spar.shape
    chunk = k if chunk_size is None else chunk_size
    if chunk < 1: raise ValueError("chunk_size must be positive")
    result = None
    for start in range(0, k, chunk):
        end = min(k, start+chunk)
        image = spar[:, start:end].reshape(b*(end-start), 1, z, y, x)
        field = displacement[:, start:end].reshape(b*(end-start), 3, z, y, x)
        partial = pull_warp(image, field).reshape(b, end-start, z, y, x).sum(1, keepdim=True)
        result = partial if result is None else result + partial
    return result
