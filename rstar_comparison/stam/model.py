"""Standalone STAM image enhancement from Gao et al. (BSPC 112, 108480).

The spatial backbone accepts weights from the original Meta SAM ViT-B
checkpoint. The paper does not specify all channel widths and patch-grid
details. This implementation uses 128-wide adapters and preserves SAM's
14-by-14 spatial window layout, with clipped edge windows. Temporal MSA uses
the same weights on a phases-by-one grid with interpolated relative positions.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


_WIDTH = 768
_HEADS = 12
_PATCH_SIZE = 16
_WINDOW_SIZE = 14
_GLOBAL_BLOCKS = (2, 5, 8, 11)
_QUERY_CHUNK = 128


def _relative_lookup(table: Tensor, length: int, resize: bool) -> Tensor:
    distance_count = 2 * length - 1
    if resize and distance_count != table.shape[0]:
        table = F.interpolate(
            table.T[None], size=distance_count, mode="linear", align_corners=False
        )[0].T
    coordinates = torch.arange(length, device=table.device)
    offsets = coordinates[:, None] - coordinates[None, :]
    return table[offsets + table.shape[0] // 2]


def _attend(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    row_positions: Tensor,
    column_positions: Tensor,
) -> Tensor:
    # SAM's decomposed position terms use the unscaled query.
    scores = (query * (query.shape[-1] ** -0.5)) @ key.transpose(-1, -2)
    row_bias = torch.einsum("bnqd,qyd->bnqy", query, row_positions)
    col_bias = torch.einsum("bnqd,qxd->bnqx", query, column_positions)
    scores = scores.unflatten(-1, (row_bias.shape[-1], col_bias.shape[-1]))
    scores = scores + row_bias.unsqueeze(-1) + col_bias.unsqueeze(-2)
    return scores.flatten(-2).softmax(dim=-1) @ value


class _SAMAttention(nn.Module):
    def __init__(self, global_spatial: bool):
        super().__init__()
        self.qkv = nn.Linear(_WIDTH, 3 * _WIDTH)
        self.proj = nn.Linear(_WIDTH, _WIDTH)
        position_count = 2 * (64 if global_spatial else _WINDOW_SIZE) - 1
        self.rel_pos_h = nn.Parameter(torch.zeros(position_count, _WIDTH // _HEADS))
        self.rel_pos_w = nn.Parameter(torch.zeros(position_count, _WIDTH // _HEADS))

    def forward(self, grid: Tensor, *, resize_relative: bool) -> Tensor:
        batch, height, width, _ = grid.shape
        tokens = height * width
        projected = self.qkv(grid).reshape(batch, tokens, 3, _HEADS, _WIDTH // _HEADS)
        query, key, value = projected.permute(2, 0, 3, 1, 4).unbind(dim=0)
        row_table = _relative_lookup(self.rel_pos_h, height, resize_relative)
        column_table = _relative_lookup(self.rel_pos_w, width, resize_relative)

        results = []
        coordinates = torch.arange(tokens, device=grid.device)
        for offset in coordinates.split(_QUERY_CHUNK):
            rows = row_table[offset // width]
            columns = column_table[offset % width]
            # Query chunking preserves the full softmax denominator. Recompute
            # chunk scores in backward to bound the live attention workspace.
            start = len(results) * _QUERY_CHUNK
            queries = query[:, :, start:start + offset.numel()]
            arguments = (queries, key, value, rows, columns)
            if tokens > _QUERY_CHUNK and queries.requires_grad:
                attended = checkpoint(_attend, *arguments, use_reentrant=False, preserve_rng_state=False)
            else:
                attended = _attend(*arguments)
            results.append(attended)

        attended = torch.cat(results, dim=2).transpose(1, 2).reshape(grid.shape)
        return self.proj(attended)


class _SAMFeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin1 = nn.Linear(_WIDTH, 4 * _WIDTH)
        self.lin2 = nn.Linear(4 * _WIDTH, _WIDTH)

    def forward(self, tokens: Tensor) -> Tensor:
        return self.lin2(F.gelu(self.lin1(tokens)))


def _window_segments(size: int) -> list[int]:
    full, remainder = divmod(size, _WINDOW_SIZE)
    return [length for length in (full * _WINDOW_SIZE, remainder) if length]


class _SAMBlock(nn.Module):
    def __init__(self, global_spatial: bool):
        super().__init__()
        self.global_spatial = global_spatial
        self.norm1 = nn.LayerNorm(_WIDTH, eps=1e-6)
        self.attn = _SAMAttention(global_spatial)
        self.norm2 = nn.LayerNorm(_WIDTH, eps=1e-6)
        self.mlp = _SAMFeedForward()

    def attend_spatially(self, grid: Tensor) -> Tensor:
        grid = self.norm1(grid)
        if self.global_spatial:
            return self.attn(grid, resize_relative=True)

        # Batch equal-sized windows together and keep only real tokens in edge
        # windows. Center slicing their position tables retains patch offsets.
        batch, height, width, channels = grid.shape
        output_rows = []
        for row_group in grid.split(_window_segments(height), dim=1):
            output_columns = []
            for group in row_group.split(_window_segments(width), dim=2):
                group_height, group_width = group.shape[1:3]
                window_height = min(group_height, _WINDOW_SIZE)
                window_width = min(group_width, _WINDOW_SIZE)
                rows = group_height // window_height
                columns = group_width // window_width
                windows = group.reshape(batch, rows, window_height, columns, window_width, channels)
                windows = windows.transpose(2, 3).reshape(-1, window_height, window_width, channels)
                attended = self.attn(windows, resize_relative=False)
                attended = attended.reshape(batch, rows, columns, window_height, window_width, channels)
                output_columns.append(attended.transpose(2, 3).reshape(group.shape))
            output_rows.append(torch.cat(output_columns, dim=2))
        return torch.cat(output_rows, dim=1)


class _Adapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.down = nn.Linear(_WIDTH, 128)
        self.up = nn.Linear(128, _WIDTH)

    def forward(self, tokens: Tensor) -> Tensor:
        return tokens + self.up(F.relu(self.down(tokens)))


class _JointBlock(nn.Module):
    def __init__(self, global_spatial: bool):
        super().__init__()
        self.sam = _SAMBlock(global_spatial).requires_grad_(False)
        self.spatial_adapter = _Adapter()
        self.temporal_adapter = _Adapter()
        self.integration_adapter = _Adapter()

    def forward(self, tokens: Tensor) -> Tensor:
        batch, phases, height, width, channels = tokens.shape
        spatial = tokens.reshape(batch * phases, height, width, channels)
        spatial = spatial + self.spatial_adapter(self.sam.attend_spatially(spatial))

        temporal = tokens.permute(0, 2, 3, 1, 4).reshape(batch * height * width, phases, 1, channels)
        time_attention = self.sam.attn(self.sam.norm1(temporal), resize_relative=True)
        temporal = temporal + self.temporal_adapter(time_attention)
        temporal = temporal.reshape(batch, height, width, phases, channels).permute(0, 3, 1, 2, 4)

        fused = spatial.reshape(tokens.shape) + temporal
        normalized = self.sam.norm2(fused)
        return fused + self.sam.mlp(normalized) + self.integration_adapter(normalized)


class _SAMPatchEmbedding(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed = nn.Conv2d(3, _WIDTH, kernel_size=_PATCH_SIZE, stride=_PATCH_SIZE)
        self.pos_embed = nn.Parameter(torch.zeros(1, 64, 64, _WIDTH))

    def forward(self, slices: Tensor) -> Tensor:
        tokens = self.patch_embed(slices.expand(-1, 3, -1, -1)).permute(0, 2, 3, 1)
        positions = self.pos_embed
        if positions.shape[1:3] != tokens.shape[1:3]:
            positions = F.interpolate(
                positions.permute(0, 3, 1, 2), size=tokens.shape[1:3],
                mode="bilinear", align_corners=False,
            ).permute(0, 2, 3, 1)
        return tokens + positions.to(dtype=tokens.dtype)


class _PriorBlock(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 4, stride=2, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            # A second 4 x 4 convolution preserves the downsampled scale.
            nn.ZeroPad2d((1, 2, 1, 2)),
            nn.Conv2d(out_channels, out_channels, 4),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class _DecoderBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.upsample = nn.ConvTranspose2d(in_channels, out_channels, 4, stride=2, padding=1)
        self.refine = nn.Sequential(
            nn.Conv3d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, features: Tensor) -> Tensor:
        batch, phases, channels, height, width = features.shape
        upsampled = self.upsample(features.reshape(batch * phases, channels, height, width))
        volume = upsampled.unflatten(0, (batch, phases)).transpose(1, 2)
        return self.refine(volume).transpose(1, 2)


class STAM(nn.Module):
    """Enhance one axial slice across phases with a phase-aligned static prior.

    Inputs are CBCT [B, T, H, W] and prior [B, 1, H, W]. Callers supply their
    consistently normalized intensities. Supply a Meta SAM ViT-B checkpoint
    for new training. A complete trained STAM state can be loaded into a
    model constructed with no SAM checkpoint.
    """

    def __init__(self, sam_checkpoint: str | Path | None = None):
        super().__init__()
        self.embedding = _SAMPatchEmbedding().requires_grad_(False)
        self.blocks = nn.ModuleList(_JointBlock(index in _GLOBAL_BLOCKS) for index in range(12))

        # Shallow to deep. The prior width matches the concatenation of the
        # decoder output and phase skip, except at the deepest scale.
        prior_channels = (32, 64, 128, 256)
        skip_channels = (16, 32, 64, 256)
        self.prior_encoder = nn.ModuleList(
            _PriorBlock(in_channels, out_channels)
            for in_channels, out_channels in zip((1, *prior_channels), prior_channels)
        )
        self.rconv = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(_WIDTH, channels * scale ** 2, 1),
                nn.ReLU(inplace=True),
                nn.PixelShuffle(scale),
            )
            for channels, scale in zip(skip_channels, (8, 4, 2, 1))
        )
        self.decoder = nn.ModuleList(
            _DecoderBlock(in_channels, out_channels)
            for in_channels, out_channels in zip(reversed(prior_channels), (64, 32, 16, 16))
        )
        # The same 2D head is applied to each phase, so neither the network
        # nor the final skip connection depends on a fixed number of phases.
        self.head = nn.Sequential(nn.Conv2d(17, 16, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(16, 1, 1))
        if sam_checkpoint is not None:
            self.load_sam(sam_checkpoint)

    def load_sam(self, path: str | Path) -> None:
        """Load the patch embedding and all twelve frozen SAM ViT-B blocks."""
        weights = torch.load(Path(path), map_location="cpu", weights_only=True)
        if not isinstance(weights, Mapping):
            raise ValueError("expected a SAM ViT-B checkpoint mapping")
        weights = weights.get("state_dict", weights)
        if not isinstance(weights, Mapping):
            raise ValueError("expected a SAM ViT-B state_dict mapping")

        names = {
            "embedding.pos_embed": "image_encoder.pos_embed",
            "embedding.patch_embed.weight": "image_encoder.patch_embed.proj.weight",
            "embedding.patch_embed.bias": "image_encoder.patch_embed.proj.bias",
        }
        names.update({
            f"blocks.{index}.sam.{name}": f"image_encoder.blocks.{index}.{name}"
            for index, block in enumerate(self.blocks)
            for name in block.sam.state_dict()
        })
        model_state = self.state_dict()
        missing, invalid = [], []
        for target, source in names.items():
            if source not in weights:
                missing.append(source)
                continue
            tensor = weights[source]
            if (not torch.is_tensor(tensor) or tensor.shape != model_state[target].shape
                    or not tensor.is_floating_point() or not torch.isfinite(tensor).all()):
                invalid.append(source)
        if missing or invalid:
            raise ValueError(f"incompatible SAM ViT-B checkpoint: missing={missing}, invalid={invalid}")

        self.load_state_dict({target: weights[source] for target, source in names.items()}, strict=False)

    def forward(self, cbct: Tensor, prior: Tensor) -> Tensor:
        if cbct.ndim != 4 or min(cbct.shape) == 0:
            raise ValueError("cbct must have nonempty shape [B, T, H, W]")
        batch, phases, height, width = cbct.shape
        if prior.shape != (batch, 1, height, width):
            raise ValueError("prior must have shape [B, 1, H, W] aligned with cbct")

        # Two patches per spatial dimension keep prior BatchNorm valid for a
        # singleton batch even during a tiny training smoke test.
        pad_height = max(_PATCH_SIZE * 2, height + (-height % _PATCH_SIZE)) - height
        pad_width = max(_PATCH_SIZE * 2, width + (-width % _PATCH_SIZE)) - width
        padding = (0, pad_width, 0, pad_height)
        cbct = F.pad(cbct, padding)
        prior = F.pad(prior, padding)

        tokens = self.embedding(cbct.flatten(0, 1).unsqueeze(1)).unflatten(0, (batch, phases))
        phase_features, prior_features = [], []
        for stage, (rconv, prior_block) in enumerate(zip(self.rconv, self.prior_encoder)):
            for index in range(stage * 3, (stage + 1) * 3):
                block = self.blocks[index]
                if self.training and torch.is_grad_enabled():
                    tokens = checkpoint(block, tokens, use_reentrant=False, preserve_rng_state=False)
                else:
                    tokens = block(tokens)
            phase_map = tokens.flatten(0, 1).permute(0, 3, 1, 2)
            phase_features.append(rconv(phase_map).unflatten(0, (batch, phases)))
            prior = prior_block(prior)
            prior_features.append(prior)

        decoded = phase_features[-1]
        for stage, decoder in enumerate(self.decoder):
            level = len(self.decoder) - stage - 1
            decoded = decoder(decoded + prior_features[level].unsqueeze(1))
            if level > 0:
                decoded = torch.cat((decoded, phase_features[level - 1]), dim=2)
        head_input = torch.cat((decoded, cbct.unsqueeze(2)), dim=2).flatten(0, 1)
        corrected = self.head(head_input).squeeze(1).unflatten(0, (batch, phases))
        return corrected[:, :, :height, :width]
