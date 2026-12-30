from pathlib import Path

import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


def stamp(path, full=False):
    s = Path(path).stat()
    if full:
        return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]
    return [s.st_ino, s.st_size, s.st_mtime_ns]


def cache_layout(width):
    spatial = (300, width, width)
    return {
        "prior": spatial,
        "cbct": (10, *spatial),
        "target": (10, *spatial),
        "valid_mask": (10, 300, width, width // 8),
    }


def cache_dtype(width, key):
    return np.dtype("u1" if key == "valid_mask" else ("<i2" if width == 512 else "<f4"))
