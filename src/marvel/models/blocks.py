import torch
from torch import nn


class AxisMix(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.xy = nn.Conv3d(in_channels, out_channels, (1, 3, 3), padding=(0, 1, 1))
        self.z = nn.Conv3d(in_channels, out_channels, (1, 3, 1), padding=(0, 1, 0))
        self.temporal = nn.Conv3d(in_channels, out_channels, (3, 1, 1), padding=(1, 0, 0))
        self.z_enabled = True
        self.activation = nn.LeakyReLU(0.01)

    def forward(self, x):
        b, c, k, z, y, w = x.shape
        xy = self.xy(x.reshape(b, c, k*z, y, w)).reshape(b, -1, k, z, y, w)
        packed = x.reshape(b, c, k, z, y*w)
        out = xy + self.temporal(packed).reshape(b, -1, k, z, y, w)
        if self.z_enabled:
            out = out + self.z(packed).reshape(b, -1, k, z, y, w)
        return self.activation(out)


class MSTCBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.layers = nn.ModuleList([AxisMix(in_channels, out_channels), AxisMix(out_channels, out_channels)])

    def forward(self, x):
        for layer in self.layers: x = layer(x)
        return x


class CrossDimensionSkip(nn.Module):
    def __init__(self, in_channels, k, out_channels):
        super().__init__()
        self.k = k
        self.projection = nn.Conv3d(in_channels*k, out_channels, 1)
        self.activation = nn.LeakyReLU(0.01)

    def forward(self, x):
        b, c, k, z, y, w = x.shape
        if k != self.k: raise ValueError("skip K mismatch")
        return self.activation(self.projection(x.reshape(b, c*k, z, y, w)))


class SpatialMix(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.xy = nn.Conv3d(in_channels, out_channels, (1, 3, 3), padding=(0, 1, 1))
        self.z = nn.Conv3d(in_channels, out_channels, (3, 1, 1), padding=(1, 0, 0))
        self.z_enabled = True
        self.activation = nn.LeakyReLU(0.01)

    def forward(self, x):
        out = self.xy(x)
        if self.z_enabled: out = out + self.z(x)
        return self.activation(out)


class SeparableConv3dBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.layers = nn.Sequential(SpatialMix(in_channels, out_channels), SpatialMix(out_channels, out_channels))

    def forward(self, x):
        return self.layers(x)
