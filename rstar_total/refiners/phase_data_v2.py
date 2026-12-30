"""MARVEL spatial grids shared by training and inference."""

import numpy as np

CORE = (16, 64, 64)
HALO = (8, 16, 16)
SCALE = 0.02


def crop_regions(origin, full, core=CORE, halo=HALO):
    full = np.asarray(full)
    core = np.minimum(core, full)
    halo = np.asarray(halo)
    origin = np.asarray(origin)
    shape = np.minimum(core + 2 * halo, full)
    start = np.clip(origin - halo, 0, full - shape)
    region = tuple(slice(int(a), int(a + n)) for a, n in zip(start, shape))
    center = tuple(slice(int(a), int(a + n)) for a, n in zip(origin - start, core))
    return region, center


def coordinates(region, shape):
    vectors = [
        (np.arange(s.start, s.stop, dtype=np.float32) / max(n - 1, 1)) * 2 - 1
        for s, n in zip(region, shape)
    ]
    return np.stack(np.meshgrid(*vectors, indexing="ij"), axis=0)
