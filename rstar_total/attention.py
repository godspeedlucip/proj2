"""PIDA-Net Fig. 3 and Eqs. (4)-(7) on independent 2-D feature planes."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def recompute(fn, *tensors):
    # All calls here are deterministic (no dropout or stochastic depth).
    if torch.is_grad_enabled() and any(t.requires_grad for t in tensors):
        return checkpoint(fn, *tensors, use_reentrant=False, preserve_rng_state=False)
    return fn(*tensors)


def _selected_probability(q, k, index):
    return (q @ k).softmax(-1).gather(-1, index)


def match_planes(query, key, query_chunk):
    """Top-1 cosine location, raw dot-product softmax weight as in RSTAR-PIDA v1.

    Only split queries. Every softmax sees *all* keys of its own plane.
    Recompute probabilities a chunk at a time in backward to avoid retaining
    quadratic softmax activations for every plane.
    """
    if query_chunk < 1 or query.shape[:2] != key.shape[:2]:
        raise ValueError("Invalid query chunk or Q/K dimensions")
    with torch.autocast(query.device.type, enabled=False):
        q = query.float().flatten(2).transpose(1, 2)
        k = key.float().flatten(2)
        unit_k = F.normalize(k.detach(), dim=1)
        indices, strengths = [], []
        for rows in q.split(query_chunk, dim=1):
            unit_q = F.normalize(rows.detach(), dim=-1)
            index = (unit_q @ unit_k).argmax(-1, keepdim=True)
            strengths.append(recompute(_selected_probability, rows, k, index))
            indices.append(index)
        return torch.cat(indices, 1).squeeze(-1), torch.cat(strengths, 1).squeeze(-1)


def modulated_sample(value, centers, offsets, masks, kernel):
    """Bilinear sampling at p_i + p_j + delta_p_j, row-major (dy, dx) pairs."""
    n, c, h, w = value.shape
    y, x = offsets.shape[-2:]
    with torch.autocast(value.device.type, enabled=False):
        radius = torch.arange(-1, 2, device=value.device)
        base = torch.stack(torch.meshgrid(radius, radius, indexing="ij"), -1).reshape(9, 2)
        reference = torch.stack((centers // w, centers % w), -1)
        shifts = offsets.float().reshape(n, 9, 2, y * x).permute(0, 3, 1, 2)
        sy, sx = (reference.unsqueeze(2) + base + shifts).unbind(-1)
        grid = torch.stack(((2 * sx + 1) / w - 1, (2 * sy + 1) / h - 1), -1)
        sampled = F.grid_sample(
            value.float(), grid, mode="bilinear", padding_mode="zeros", align_corners=False
        )
        sampled = sampled * masks.float().flatten(2).transpose(1, 2)[:, None]
        flat = sampled.transpose(2, 3).reshape(n, c * 9, y, x)
        return F.conv2d(flat, kernel.float().reshape(-1, c * 9, 1, 1))


class DeformableAttention(nn.Module):
    def __init__(self, value_channels, decoder_channels, query_chunk=512):
        super().__init__()
        if query_chunk < 1:
            raise ValueError("query_chunk must be positive")
        self.query_chunk = query_chunk
        channels = value_channels + decoder_channels
        self.offset = nn.Conv2d(channels, 18, 3, padding=1)
        self.mask = nn.Conv2d(channels, 9, 3, padding=1)
        self.kernel = nn.Parameter(torch.empty(decoder_channels, value_channels, 3, 3))
        nn.init.kaiming_uniform_(self.kernel, a=math.sqrt(5))
        # Start sampling a regular 3x3 around each matched center.
        for layer in (self.offset, self.mask):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def _transfer(self, value, features, centers):
        n, c = value.shape[:2]
        h, w = features.shape[-2:]
        warped = value.flatten(2).gather(2, centers[:, None].expand(n, c, -1))
        context = torch.cat((features, warped.reshape(n, c, h, w)), dim=1)
        offsets = 10.0 * self.offset(context).float().tanh()
        masks = self.mask(context).float().sigmoid()
        return modulated_sample(value, centers, offsets, masks, self.kernel)

    def forward(self, query, key, value, features):
        if (
            query.ndim != 4
            or key.ndim != 4
            or value.ndim != 4
            or features.ndim != 4
            or query.shape[0] != features.shape[0]
            or key.shape[0] != value.shape[0]
            or query.shape[-2:] != features.shape[-2:]
            or key.shape[-2:] != value.shape[-2:]
        ):
            raise ValueError("Expected paired target Q/F and reference K/V on 2-D planes")
        centers, weights = match_planes(query, key, self.query_chunk)
        result = recompute(self._transfer, value, features, centers)
        return (result * weights.reshape(-1, 1, *features.shape[-2:])).to(features.dtype)
