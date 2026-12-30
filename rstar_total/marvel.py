"""Online MARVEL using only the current parent, FDK and static prior."""

import json
from itertools import product
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .refiners.observed_aniso import (
    ANISO_FACTOR,
    aniso_coordinates,
    sample_aniso_correction,
    z_regions,
)
from .refiners.observed_coarse import (
    CoarseObservedRefiner,
    CoarseResidualEnsemble,
    coarse_coordinates,
    sample_coarse_correction,
)
from .refiners.observed_inference import ObservedEnsemble
from .refiners.observed_refiner import ObservedMotionRefiner
from .refiners.phase_data_v2 import CORE, HALO, coordinates, crop_regions
from .refiners.phase_inference_v2 import tile_origins

OPTIONS = json.loads(Path(__file__).with_name("marvel_options.json").read_text())
FUSION = json.loads(Path(__file__).with_name("fusion.json").read_text())


def region(origin, core):
    return (slice(None), *(slice(i, i + k) for i, k in zip(origin, core)))


def _pool(v, factor):
    pads = tuple(x for n, k in zip(v.shape[1:][::-1], factor[::-1]) for x in (0, (-n) % k))
    a = F.pad(v[None], pads, mode="replicate") if any(pads) else v[None]
    return F.avg_pool3d(a, factor, factor)[0]


def _run(fn, *args):
    if torch.is_grad_enabled():
        return checkpoint(fn, *args, use_reentrant=False)
    return fn(*args)


def _delta(model, h, f, p, coords, ids, spacing):
    if spacing is None:
        y = model(h, f, p, ids, coords)
    else:
        y, _ = model(h, f, p, spacing, ids, coords, motion=True)
    return (y - h[ids]).float()


class ImageMarvel(nn.Module):
    def __init__(self, cfg=FUSION, target_batch=2):
        super().__init__()
        if not 1 <= target_batch <= 10:
            raise ValueError("Invalid target batch size")
        self.target_batch = target_batch
        self.cfg = cfg
        nets = [
            (ObservedMotionRefiner if i < 3 else CoarseObservedRefiner)(**opt["model_options"])
            for i, opt in enumerate(OPTIONS)
        ]
        if "fine" in cfg:
            paths = [*cfg["fine"], cfg["coarse"], *cfg["aniso"]]
            if len(cfg["fine"]) != 3 or len(cfg["aniso"]) != 2:
                raise ValueError("Expected 3 fine, 1 coarse and 2 anisotropic members")
            for model, path in zip(nets, paths):
                model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
        self.fine = ObservedEnsemble(nets[:3], [True] * 3, cfg["fine_weights"])
        self.coarse = nets[3]
        self.aniso = CoarseResidualEnsemble(nets[4:], cfg["aniso_weights"])

    def _predict(self, group, h, f, p, coords, spacing=None):
        # Recompute members independently to bound backward memory.
        pairs = list(zip(group.models, group.weights)) if group is not self.coarse else [(group, 1.0)]
        parts = []
        for i in range(0, len(h), self.target_batch):
            ids = list(range(i, min(len(h), i + self.target_batch)))
            parts.append(sum(w * _run(_delta, m, h, f, p, coords, ids, spacing) for m, w in pairs))
        return torch.cat(parts)

    def _context(self, h, f, p, aniso):
        factor = ANISO_FACTOR if aniso else (4, 4, 4)
        make_coords = aniso_coordinates if aniso else coarse_coordinates
        coords = torch.as_tensor(make_coords(p.shape), device=h.device)
        h, f, p = (_run(_pool, x, factor) for x in (h, f, p[None]))
        if not aniso:
            return self._predict(self.coarse, h, f, p[0], coords)
        z, y, x = h.shape[1:]
        k = min(8, z)
        out = torch.zeros_like(h)
        counts = h.new_zeros(z)
        for start, _, _ in tile_origins((z, y, x), (k, y, x), (0, 0, 0)):
            reg, center = z_regions(z, start, k, 4)
            d = self._predict(self.aniso, h[:, reg], f[:, reg], p[0, reg], coords[:, reg])
            out[:, start : start + k] += d[:, center]
            counts[start : start + k] += 1
        return out / counts[None, :, None, None]

    def forward(self, h, f, p, spacing, origins=None, core=CORE, shift_tta=False):
        core = tuple(min(k, n) for k, n in zip(core, p.shape))
        full = origins is None
        if full:
            origins = tile_origins(p.shape, core, (0, 0, 0))
            if shift_tta:
                axes = [
                    sorted({0, n - k, *range(max(1, k // 2), n - k + 1, k)})
                    for n, k in zip(p.shape, core)
                ]
                origins = dict.fromkeys([*origins, *product(*axes)])
            result, count = torch.zeros_like(h), torch.zeros_like(p)
        coarse = self._context(h, f, p, False)
        aniso = self._context(h, f, p, True)
        a, b, c = self.cfg["base_scales"]
        alpha = self.cfg["local_phase_filter"]
        patches = []
        for o in origins:
            reg, center = crop_regions(o, p.shape, core, HALO)
            coords = torch.as_tensor(coordinates(reg, p.shape), device=h.device)
            seq = (slice(None), *reg)
            fine = self._predict(self.fine, h[seq], f[seq], p[reg], coords, spacing)
            d = (
                a * fine[(slice(None), *center)]
                + b * sample_coarse_correction(coarse, o, core)
                + c * sample_aniso_correction(aniso, o, core)
            )
            prev = torch.cat([d[:1], d[:-1]])
            nxt = torch.cat([d[1:], d[-1:]])
            delta = (1 - alpha) * d + alpha * 0.25 * (prev + 2 * d + nxt)
            dst = region(o, core)
            if full:
                result[dst] += delta
                count[dst[1:]] += 1
            else:
                patches.append(h[dst] + delta)
        return h + result / count[None] if full else torch.stack(patches)
