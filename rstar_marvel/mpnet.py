"""Stage II MP-Net from the local MARVEL reproduction.

The parameter names and tensor layout match its Stage II checkpoints.
"""

import torch
from torch import nn
from torch.nn import functional as F

from .windows import WINDOW_COUNT


class _AxisMix(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.xy = nn.Conv3d(in_channels, out_channels, (1, 3, 3), padding=(0, 1, 1))
        self.z = nn.Conv3d(in_channels, out_channels, (1, 3, 1), padding=(0, 1, 0))
        self.temporal = nn.Conv3d(in_channels, out_channels, (3, 1, 1), padding=(1, 0, 0))
        self.activation = nn.LeakyReLU(.01)

    def forward(self, inputs):
        batch, channels, windows, depth, height, width = inputs.shape
        shape = (batch, -1, windows, depth, height, width)
        planes = inputs.reshape(batch, channels, windows * depth, height, width)
        mixed = self.xy(planes).reshape(shape)
        packed = inputs.reshape(batch, channels, windows, depth, height * width)
        mixed = mixed + self.temporal(packed).reshape(shape)
        mixed = mixed + self.z(packed).reshape(shape)
        return self.activation(mixed)


class _CrossDimensionSkip(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.projection = nn.Conv3d(channels * WINDOW_COUNT, channels, 1)
        self.activation = nn.LeakyReLU(.01)

    def forward(self, inputs):
        batch, channels, windows, depth, height, width = inputs.shape
        packed = inputs.reshape(batch, channels * windows, depth, height, width)
        return self.activation(self.projection(packed))


class _SpatialMix(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.xy = nn.Conv3d(in_channels, out_channels, (1, 3, 3), padding=(0, 1, 1))
        self.z = nn.Conv3d(in_channels, out_channels, (3, 1, 1), padding=(1, 0, 0))
        self.activation = nn.LeakyReLU(.01)

    def forward(self, inputs):
        return self.activation(self.xy(inputs) + self.z(inputs))


class _TwoLayerBlock(nn.Module):
    def __init__(self, layer, in_channels, out_channels):
        super().__init__()
        self.layers = nn.Sequential(layer(in_channels, out_channels), layer(out_channels, out_channels))

    def forward(self, inputs):
        return self.layers(inputs)


class MPNet(nn.Module):
    """Predict 12 XYZ velocity fields in model-grid voxels from a short scan."""

    def __init__(self, *, k=WINDOW_COUNT, channels=(8, 16, 32, 64, 96, 128)):
        super().__init__()
        if k != WINDOW_COUNT:
            raise ValueError("Independent MP-Net must use twelve windows")
        widths = tuple(channels)
        if not widths or any(type(width) is not int or width < 1 for width in widths):
            raise ValueError("MP-Net channel widths must be positive integers")
        self.encoders = nn.ModuleList(
            _TwoLayerBlock(_AxisMix, a, b) for a, b in zip((2, *widths[:-1]), widths)
        )
        self.skips = nn.ModuleList(_CrossDimensionSkip(width) for width in widths)
        self.decoders = nn.ModuleList(
            _TwoLayerBlock(_SpatialMix, large + small, small)
            for small, large in reversed(tuple(zip(widths, widths[1:])))
        )
        self.head = nn.Conv3d(widths[0], 3 * WINDOW_COUNT, 1)
        nn.init.normal_(self.head.weight, 0., 1e-5)
        nn.init.zeros_(self.head.bias)

    def forward(self, inputs):
        if inputs.ndim != 6 or inputs.shape[1:3] != (2, WINDOW_COUNT):
            raise ValueError("MP-Net requires [B,2,12,Z,Y,X]")
        features = []
        for level, (encoder, skip) in enumerate(zip(self.encoders, self.skips)):
            if level:
                batch, channels, windows, depth, height, width = inputs.shape
                stride = (2 if level == 1 else 1, 2, 2)
                kernel = tuple(min(n, s) for n, s in zip((depth, height, width), stride))
                packed = inputs.permute(0, 2, 1, 3, 4, 5).reshape(batch * windows, channels, depth, height, width)
                pooled = F.avg_pool3d(packed, kernel, stride=kernel, ceil_mode=True)
                inputs = pooled.reshape(batch, windows, channels, *pooled.shape[2:]).permute(0, 2, 1, 3, 4, 5)
            inputs = encoder(inputs)
            features.append(skip(inputs))
        decoded = features[-1]
        for decoder, skip in zip(self.decoders, reversed(features[:-1])):
            decoded = F.interpolate(decoded, size=skip.shape[2:], mode="trilinear", align_corners=True)
            decoded = decoder(torch.cat((decoded, skip), dim=1))
        return self.head(decoded).reshape(inputs.shape[0], WINDOW_COUNT, 3, *decoded.shape[2:])
