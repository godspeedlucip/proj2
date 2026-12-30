"""Explicit NumPy half encoding before HDF5 writes.

The local HDF5 conversion from float32 to float16 fails exponent carry near
power-of-two boundaries (for example 0.999924 -> 0.5 instead of 1.0).
Always hand HDF5 an already encoded float16 array, and reject overflow.
"""

import numpy as np

HALF_ENCODING = "numpy_float16_round_to_nearest_v1"


def encode_image_half(values):
    x = np.asarray(values)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite image before half encoding")
    with np.errstate(over="ignore", invalid="ignore"):
        out = x.astype(np.float16, copy=False)
    if not np.isfinite(out).all():
        raise ValueError("Image overflow during half encoding")
    return out
