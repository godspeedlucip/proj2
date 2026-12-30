"""Pooled FDK and static prior. Contexts never contain reconstruction targets."""

import json
import math

import numpy as np
import torch
import torch.nn.functional as F

from rstar4d.utils.io import sha256

from .refiners.observed_aniso import sample_aniso_correction as sample_grid

FACTOR = (8, 4, 4)
PATCHES = ((16, 128, 128), (32, 96, 96), (64, 64, 64))
STEPS = 256


def context_volume(x):
    pads = tuple(n for s, k in zip(x.shape[1:][::-1], FACTOR[::-1]) for n in (0, (-s) % k))
    x = F.pad(x[None], pads, mode="replicate") if any(pads) else x[None]
    return F.avg_pool3d(x, FACTOR, FACTOR)[0]


def sample(values, origin, shape, factors):
    return sample_grid(values, origin, shape, factor=factors)


class PatchData:
    def __init__(self, cases, train, ident, root):
        self.low = {}
        index = json.loads((root / "index.json").read_text())
        if (
            index["data"] != ident
            or index["factor"] != list(FACTOR)
            or set(index["files"]) != set(train)
        ):
            raise ValueError("Wrong low-resolution cache or training split")
        for case in train:
            path = root / (case + ".npy")
            if sha256(path) != index["files"][case]:
                raise ValueError(f"Corrupt context for {case}")
            value = np.load(path, allow_pickle=False)
            expected = (11, *(math.ceil(n / k) for n, k in zip(cases[case]["shape"][1:], FACTOR)))
            if value.shape != expected or value.dtype != np.float32 or not np.isfinite(value).all():
                raise ValueError(f"Invalid context {case}")
            self.low[case] = torch.from_numpy(value)
