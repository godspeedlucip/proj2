"""Mask-based Swin Transformer from Cao et al. (CMPB 262, 108637, 2025)."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torchvision.models.swin_transformer import PatchMerging, SwinTransformerBlock


class _MaskedSwinLayer(SwinTransformerBlock):
    """Swin V1 attention with training-only replacement of normalized feature tokens."""

    def __init__(self, channels: int, shift: int):
        super().__init__(
            dim=channels,
            num_heads=6,
            window_size=[8, 8],
            shift_size=[shift, shift],
            mlp_ratio=2,
        )
        self.mask_token = nn.Parameter(torch.zeros(channels))

    def forward(self, features: Tensor) -> Tensor:
        normalized = self.norm1(features)
        if self.training:
            batch, height, width, _ = normalized.shape
            spatial_tokens = height * width
            # Sampling independently per slice gives exactly floor(25% * H * W).
            scores = torch.rand(batch, spatial_tokens, device=normalized.device)
            positions = scores.topk(spatial_tokens // 4, dim=1, largest=False).indices
            masked = torch.zeros_like(scores, dtype=torch.bool)
            masked.scatter_(1, positions, True)
            normalized = torch.where(
                masked.reshape(batch, height, width, 1),
                self.mask_token.to(dtype=normalized.dtype),
                normalized,
            )

        features = features + self.stochastic_depth(self.attn(normalized))
        return features + self.stochastic_depth(self.mlp(self.norm2(features)))


class _MaskedSwinBlock(nn.Module):
    """Six masked Swin layers and a residual 3×3 convolution."""

    def __init__(self, channels: int, input_channels: int | None):
        super().__init__()
        self.merge = nn.Identity() if input_channels is None else PatchMerging(input_channels)
        self.layers = nn.Sequential(
            *(_MaskedSwinLayer(channels, shift) for shift in (0, 4, 0, 4, 0, 4))
        )
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, features: Tensor) -> Tensor:
        features = self.merge(features)
        residual = self.layers(features).permute(0, 3, 1, 2)
        return features + self.conv(residual).permute(0, 2, 3, 1)


class MBST(nn.Module):
    """Enhance independent 2D CBCT slices in a [batch, phases, height, width] tensor.

    The paper leaves the stage transitions, shift schedule, and upsampling
    details open. This implementation uses Swin V1 2×2 patch merging, alternates
    unshifted and half-window attention, and reconstructs the slice with three
    learned 2× pixel shuffle steps and a one-channel 3×3 projection. Patch
    merging pads odd sizes, so crop after upsampling to preserve the input
    dimensions.
    """

    def __init__(self):
        super().__init__()
        channels = (60, 120, 240, 480)
        self.embedding = nn.Conv2d(1, channels[0], kernel_size=1)
        self.stages = nn.Sequential(
            _MaskedSwinBlock(channels[0], input_channels=None),
            *(
                _MaskedSwinBlock(current, input_channels=previous)
                for previous, current in zip(channels[:-1], channels[1:])
            ),
        )

        upsample = []
        for current, output in zip(reversed(channels[1:]), reversed(channels[:-1])):
            upsample.extend(
                [nn.Conv2d(current, 4 * output, kernel_size=3, padding=1), nn.PixelShuffle(2)]
            )
        self.upsample = nn.Sequential(
            *upsample, nn.Conv2d(channels[0], 1, kernel_size=3, padding=1)
        )

    def forward(self, cbct: Tensor, prior: Tensor | None = None) -> Tensor:
        """Return per-phase reconstructions. The shared interface's prior is unused."""
        if cbct.ndim != 4 or any(size == 0 for size in cbct.shape):
            raise ValueError("MBST expects a nonempty [batch, phases, height, width] tensor.")

        batch, phases, height, width = cbct.shape
        slices = cbct.reshape(batch * phases, 1, height, width)
        features = self.embedding(slices).permute(0, 2, 3, 1)
        features = self.stages(features).permute(0, 3, 1, 2)
        reconstructed = self.upsample(features)[..., :height, :width]
        return reconstructed.reshape(batch, phases, height, width)
