"""Tiled no-PAR inference. Exactly three observed image arrays are accepted."""

from itertools import product

import numpy as np
import torch

from .phase_data_v2 import CORE, HALO, coordinates, crop_regions
from .phase_inference_v2 import tile_origins


@torch.no_grad()
def predict_observed_volume(
    model,
    arrays,
    spacing,
    *,
    core=CORE,
    halo=HALO,
    overlap=(0, 0, 0),
    device="cuda",
    amp=True,
    motion=True,
    target_batch=4,
    tta_xy=False,
    shift_tta=False,
    taper_blend=False,
    progress=None,
):
    if set(arrays) != {"parent", "sparse", "static"}:
        raise ValueError("Inference accepts only parent, sparse and static")
    p = arrays["parent"]
    s = arrays["sparse"]
    prior = arrays["static"]
    if p.ndim != 4 or s.shape != p.shape or prior.shape != p.shape[1:] or target_batch < 1:
        raise ValueError("Invalid observed geometry")
    t, *shape = p.shape
    core = tuple(min(k, n) for k, n in zip(core, shape))
    overlap = tuple(min(o, k - 1) for o, k in zip(overlap, core))
    origins = list(tile_origins(shape, core, overlap))
    if shift_tta:
        if any(overlap):
            raise ValueError("Shifted context TTA uses the original nonoverlapping core stride")
        axes = []
        for n, c in zip(shape, core):
            last = n - c
            axes.append(sorted(set([0, last] + list(range(max(1, c // 2), last + 1, c)))))
        origins = list(dict.fromkeys(origins + list(product(*axes))))
    if taper_blend:
        w = [np.maximum(0.1, np.sin(np.pi * (np.arange(c, dtype=np.float32) + 0.5) / c)) for c in core]
        tile_weight = (w[0][:, None, None] * w[1][None, :, None] * w[2][None, None, :]).astype(
            np.float32
        )
    else:
        tile_weight = 1.0
    result = np.zeros(p.shape, np.float32)
    denom = np.zeros(shape, np.float32)
    count = support = 0
    model.eval()
    dev = torch.device(device)
    spacing = torch.as_tensor(spacing, device=dev, dtype=torch.float32)
    flips = ((), (-1,), (-2,), (-2, -1)) if tta_xy else ((),)
    for i, origin in enumerate(origins):
        region, center = crop_regions(origin, shape, core, halo)
        dst = tuple(slice(a, a + n) for a, n in zip(origin, core))
        seq = (slice(None), *region)
        parent = torch.as_tensor(np.asarray(p[seq], np.float32), device=dev)
        sparse = torch.as_tensor(np.asarray(s[seq], np.float32), device=dev)
        static = torch.as_tensor(np.asarray(prior[region], np.float32), device=dev)
        coords = torch.as_tensor(coordinates(region, shape), device=dev)
        for j in range(0, t, target_batch):
            ids = list(range(j, min(j + target_batch, t)))
            deltabase = parent[(slice(j, j + len(ids)), *center)]
            delta = torch.zeros_like(deltabase, dtype=torch.float32)
            for dims in flips:
                transform = (lambda x: x.flip(dims)) if dims else (lambda x: x)
                with torch.autocast(dev.type, dtype=torch.float16, enabled=amp and dev.type == "cuda"):
                    pred, aux = model(
                        transform(parent),
                        transform(sparse),
                        transform(static),
                        spacing,
                        ids,
                        transform(coords),
                        motion=motion,
                    )
                restored = transform(pred)
                delta += (restored[(slice(None), *center)] - deltabase).float() / len(flips)
                supp = transform(aux["support"])[(slice(None), *center)]
                support += int(supp.sum())
                count += supp.numel()
            if not torch.isfinite(delta).all():
                raise FloatingPointError("Nonfinite image-domain correction")
            result[(slice(j, j + len(ids)), *dst)] += delta.cpu().numpy() * tile_weight
        denom[dst] += tile_weight
        if progress:
            progress(i + 1, len(origins))
    if np.any(denom <= 0):
        raise RuntimeError("Incomplete coverage")
    result /= denom[None]
    result += p
    return result, dict(
        coverage=support / count,
        tiles=len(origins),
        core_zyx=list(core),
        halo_zyx=list(halo),
        overlap_zyx=list(overlap),
        target_batch=target_batch,
        tta_xy=tta_xy,
        shift_tta=shift_tta,
        taper_blend=taper_blend,
    )


class ObservedEnsemble(torch.nn.Module):
    """Validation-selected observed models, no additional inputs."""

    def __init__(self, models, motions, weights=None):
        super().__init__()
        if not models or len(models) != len(motions):
            raise ValueError("Bad ensemble")
        self.models = torch.nn.ModuleList(models)
        self.motions = tuple(motions)
        weights = [1.0] * len(models) if weights is None else list(weights)
        if (
            len(weights) != len(models)
            or any(not np.isfinite(w) or w < 0 for w in weights)
            or sum(weights) <= 0
        ):
            raise ValueError("Bad ensemble weights")
        self.weights = tuple(float(w / sum(weights)) for w in weights)

    def forward(self, parent, sparse, static, spacing, targets, coords, motion=True):
        base = parent[targets]
        delta = torch.zeros_like(base)
        support = None
        for m, f, w in zip(self.models, self.motions, self.weights):
            if w == 0:
                continue
            pred, aux = m(parent, sparse, static, spacing, targets, coords, motion=f)
            delta += (pred - base).float() * w
            support = aux["support"] if support is None else support & aux["support"]
        return base + delta, {"support": support}


def secondary_context_protocol(model_count, primary_halo, scale, halo, weights, target_batch):
    """Optional separately locked observed halo ensemble, with additive strength."""
    if not np.isfinite(scale) or not 0 <= scale <= 2:
        raise ValueError("Invalid secondary context scale")
    if scale == 0:
        if halo is not None or weights is not None:
            raise ValueError("Disabled secondary context must not specify a halo or weights")
        return None
    if (
        halo is None
        or len(halo) != 3
        or min(halo) < 0
        or tuple(halo) == tuple(primary_halo)
        or weights is None
        or len(weights) != model_count
        or any(not np.isfinite(x) or x < 0 for x in weights)
        or sum(weights) <= 0
        or target_batch < 1
    ):
        raise ValueError("Invalid alternate context protocol")
    return dict(
        scale=float(scale),
        halo=list(halo),
        weights=[float(x / sum(weights)) for x in weights],
        target_batch=int(target_batch),
    )
