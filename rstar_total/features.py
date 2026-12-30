"""Per-slice VGG feature encoders for RSTAR's three encoder grids."""

import torch
from torch import nn
from torch.nn import functional as F

from rstar4d.utils.io import sha256

from .attention import DeformableAttention
from .paths import VGG16, VGG19

VGG_HASH = {
    16: "397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0",
    19: "dcbb9e9dad569fff7a846263a77324fc34978fea2bfb039c012d710e1776ae44",
}


class VGGPlanes(nn.Module):
    """VGG prefix through relu3_3 (16) or relu3_4 (19), no classifier."""

    def __init__(self, depth):
        super().__init__()
        self.depth = depth
        layers, channels = [], 3
        for width, count in [(64, 2), (128, 2), (256, 3 if depth == 16 else 4)]:
            if layers:
                layers.append(nn.MaxPool2d(2))
            for _ in range(count):
                layers.extend((nn.Conv2d(channels, width, 3, padding=1), nn.ReLU()))
                channels = width
        self.features = nn.Sequential(*layers)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    def load_imagenet(self, filename):
        if sha256(filename) != VGG_HASH[self.depth]:
            raise ValueError(f"Wrong VGG{self.depth} weights at {filename}")
        state = torch.load(filename, map_location="cpu", weights_only=True)
        self.features.load_state_dict({k: state["features." + k] for k in self.features.state_dict()})

    def forward(self, x):
        # Project units mu/0.02, physical intensity window [0, 0.05].
        x = ((x.float() * 0.4).clamp(0, 1) - self.mean) / self.std
        fine = self.features[:4](x)
        mid = self.features[4:9](fine)
        coarse = self.features[9:](mid)
        return coarse, mid, fine


class PriorPyramid(nn.Module):
    def __init__(self, query_chunk=512, plane_batch=4):
        super().__init__()
        if plane_batch < 1:
            raise ValueError("plane_batch must be positive")
        self.plane_batch = plane_batch
        self.query = VGGPlanes(16)
        self.key = VGGPlanes(16)
        self.value = VGGPlanes(19).requires_grad_(False).eval()
        self.da = nn.ModuleDict(
            {
                name: DeformableAttention(c, d, query_chunk)
                for name, c, d in [("conv5", 256, 64), ("conv6", 128, 32), ("conv7", 64, 16)]
            }
        )

    def load_imagenet(self):
        self.query.load_imagenet(VGG16)
        self.key.load_state_dict(self.query.state_dict())
        self.value.load_imagenet(VGG19)

    def train(self, mode=True):
        super().train(mode)
        self.value.eval()
        return self

    def encode(self, source):
        # RSTAR halves Z at conv1. Never pool, match or average across T.
        b, _, t, z, h, w = source.shape
        target = F.avg_pool3d(source[:, 0], (2, 1, 1)).reshape(b * t * (z // 2), 1, h, w)
        prior = F.avg_pool3d(source[:, 1, :1], (2, 1, 1)).reshape(b * (z // 2), 1, h, w)
        q = self.query(target)
        k, v = self.key(prior), self.value(prior)
        return tuple(zip(q, k, v))

    def forward(self, name, encoded, features):
        q, k, v = encoded
        b, c, t, z, h, w = features.shape
        planes = features.permute(0, 2, 3, 1, 4, 5).reshape(b * t * z, c, h, w)
        # Map flattened (b,t,z) to (b,z) without copying K/V across all phases.
        refs = torch.arange(b * z, device=k.device).view(b, 1, z).expand(b, t, z).reshape(-1)
        parts = []
        for qi, fi, ids in zip(*(x.split(self.plane_batch) for x in (q, planes, refs))):
            parts.append(self.da[name](qi, k[ids], v[ids], fi))
        return torch.cat(parts).reshape(b, t, z, c, h, w).permute(0, 3, 1, 2, 4, 5)
