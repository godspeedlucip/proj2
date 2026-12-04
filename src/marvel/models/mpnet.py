import math
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..config import ModelConfig
from .blocks import MSTCBlock, CrossDimensionSkip, SeparableConv3dBlock, AxisMix, SpatialMix


def build_network_input(spar: Tensor, fdk: Tensor, intensity_scale: float) -> Tensor:
    if not math.isfinite(intensity_scale) or intensity_scale <= 0:
        raise ValueError("intensity_scale must be positive and finite")
    if spar.ndim != 5 or fdk.shape != (spar.shape[0], 1, *spar.shape[2:]):
        raise ValueError("SPAR/FDK shape mismatch")
    k = spar.shape[1]
    return torch.stack((fdk.expand(-1, k, -1, -1, -1)/intensity_scale, spar*k/intensity_scale), 1)


class MPNet(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        widths = tuple(config.channels)
        self.encoders = nn.ModuleList([MSTCBlock(a, b) for a, b in zip((2, *widths[:-1]), widths)])
        self.skips = nn.ModuleList([CrossDimensionSkip(c, config.k, c) for c in widths])
        self.decoders = nn.ModuleList([SeparableConv3dBlock(widths[i+1]+widths[i], widths[i])
                                      for i in range(len(widths)-2, -1, -1)])
        self.head = nn.Conv3d(widths[0], 3*config.k, 1)
        nn.init.normal_(self.head.weight, 0, 1e-5)
        nn.init.zeros_(self.head.bias)
        self.shape_trace = []
        self.configure_stage(1)

    def configure_stage(self, stage: int, *, zero_z: bool = False) -> None:
        if stage not in (1, 2): raise ValueError("stage must be 1 or 2")
        self.stage = stage
        self.downsample_z = stage == 2
        for module in self.modules():
            if isinstance(module, (AxisMix, SpatialMix)):
                module.z_enabled = stage == 2
                for p in module.z.parameters():
                    p.requires_grad_(stage == 2)
                    if zero_z:
                        with torch.no_grad(): p.zero_()
        if zero_z:
            with torch.no_grad():
                self.head.weight[2::3] = 0
                self.head.bias[2::3] = 0

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 6 or x.shape[1:3] != (2, self.config.k):
            raise ValueError("MP-Net requires [B,2,K,Z,Y,X] with configured K")
        if self.stage == 1 and x.shape[3] != 1:
            raise ValueError("stage 1 expects Z=1 slices")
        features = []
        self.shape_trace = []
        for i, (encoder, skip) in enumerate(zip(self.encoders, self.skips)):
            if i:
                b, c, k, z, y, w = x.shape
                stride = (2 if i == 1 and self.downsample_z else 1, 2, 2)
                kernel = tuple(min(n, s) for n, s in zip((z, y, w), stride))
                packed = x.permute(0, 2, 1, 3, 4, 5).reshape(b*k, c, z, y, w)
                pooled = F.avg_pool3d(packed, kernel, stride=kernel, ceil_mode=True)
                x = pooled.reshape(b, k, c, *pooled.shape[2:]).permute(0, 2, 1, 3, 4, 5)
            x = encoder(x)
            self.shape_trace.append(tuple(x.shape))
            features.append(skip(x))
        decoded = features[-1]
        for decoder, skip in zip(self.decoders, reversed(features[:-1])):
            decoded = F.interpolate(decoded, size=skip.shape[2:], mode="trilinear", align_corners=True)
            decoded = decoder(torch.cat((decoded, skip), 1))
        v = self.head(decoded).reshape(x.shape[0], self.config.k, 3, *decoded.shape[2:])
        if self.stage == 1:
            v = v * v.new_tensor([1, 1, 0]).view(1, 1, 3, 1, 1, 1)
        return v
