"""Stage II Gaussian overlap-add, matching the Junyun full-scan evaluation."""

from itertools import product

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from rstar4d.inference.sliding_window import gaussian_weight, starts
from rstar4d.models import forward_volume

from .marvel import region

TILE = (32, 128, 128)
OVERLAP = (16, 64, 64)


def _host_patch(net, f, p, tile):
    x = torch.stack([f, p.expand_as(f)])
    if tuple(f.shape[1:]) != tile:
        pad = tuple(i for n, k in zip(f.shape[1:][::-1], tile[::-1]) for i in (0, k - n))
        x = F.pad(x, pad, mode="replicate")
    return forward_volume(net, x[None])[0, 0].float()


def tiled_host(net, f, p, tile=TILE, overlap=OVERLAP, recompute=True):
    """Gaussian overlap-add retains the graph, replaying one window at a time."""
    axes = [starts(n, k, o, a) for n, k, o, a in zip(p.shape, tile, overlap, (2, 8, 8))]
    weight = torch.as_tensor(gaussian_weight(tile), device=f.device)
    out, norm = torch.zeros_like(f), torch.zeros_like(p)
    for origin in product(*axes):
        dst = region(origin, tile)
        a, b = f[dst], p[dst[1:]]
        if recompute and torch.is_grad_enabled():
            pred = checkpoint(_host_patch, net, a, b, tile, use_reentrant=False)
        else:
            pred = _host_patch(net, a, b, tile)
        clip = tuple(slice(n) for n in b.shape)
        out[dst] += pred[(slice(None), *clip)] * weight[clip]
        norm[dst[1:]] += weight[clip]
    return out / norm[None]
