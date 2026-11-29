"""WUTrans-MoCo reimplementation of Yuan et al., doi:10.1016/j.bspc.2024.107197.

NGJO-Net fits an attenuation field from independent same-subject planning CT
and each phase's measured projections, jointly updating the field and a rigid
offset per selected view. WUTrans and SEFF train on a separate labelled cohort.

Reported steps are Adam at 1e-4 for 90,000 cohort updates, halved at 30,000
and 60,000, and the Fig. 1–4 architecture and losses. Where specifics were
omitted, use a Fourier-feature SIREN for NeRP embedding, Euler pose corrections
over measured gantry poses, MIND six-neighbour patch descriptors, and a
four-scale multireceptive-field Seg-CNN. NGJO uses the L1 projection error
stated in the prose accompanying Eq. (3). Eq. (8) and Eq. (9) reuse lambda_HL
and omit lambda_DCC in print. Here DCC weights Dice inside the HF term and
HL balances that term against LF, following the authors' text. SEFF uses an
explicit cohort-only high-quality CBCT target and MSE because its training
objective is unreported. The data loader supplies aligned voxel grids and
physical attenuation to skip any cohort-specific HU calibration.
"""
from dataclasses import asdict, dataclass, fields
from math import sqrt

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ..acquisition import grid_bounds, ray_box_interval


@dataclass(frozen=True)
class WUTransConfig:
    seed: int = 2026
    ngjo_prior_steps: int = 1500
    ngjo_projection_steps: int = 2000
    ngjo_prior_lr: float = 1e-4
    ngjo_projection_lr: float = 1e-4
    ngjo_pose_lr: float = 1e-3
    ngjo_width: int = 128
    ngjo_layers: int = 6
    ngjo_fourier_features: int = 64
    ngjo_fourier_scale: float = 4.0
    ngjo_coordinate_batch: int = 8192
    ngjo_views_per_step: int = 2
    ngjo_rays_per_view: int = 256
    ngjo_samples_per_ray: int = 128
    ngjo_render_chunk: int = 32768
    views_per_phase: int = 20
    registration_steps: int = 90000
    registration_lr: float = 1e-4
    registration_milestones: tuple = (30000, 60000)
    voxel_scale_mu: float = 0.022
    width: int = 16
    num_classes: int = 7
    attention_heads: int = 4
    window: int = 4
    fusion_width: int = 16
    lambda_hf: float = 1.0
    lambda_lf: float = 1.0
    lambda_dcc: float = 1.0
    lambda_hl: float = 0.01
    segmentation_weight: float = 1.0
    fusion_weight: float = 1.0

    @classmethod
    def smoke(cls, **overrides):
        settings = dict(
            ngjo_prior_steps=8, ngjo_projection_steps=6, ngjo_width=16, ngjo_layers=2,
            ngjo_fourier_features=6, ngjo_coordinate_batch=256, ngjo_rays_per_view=18,
            ngjo_samples_per_ray=12, ngjo_render_chunk=8192, registration_steps=3,
            registration_milestones=(2,), width=4, attention_heads=2, window=2,
            fusion_width=4,
        )
        settings.update(overrides)
        return cls(**settings)


def _config(config):
    if config is None:
        config = WUTransConfig()
    if isinstance(config, dict):
        settings = dict(config)
        preset = settings.pop("preset", settings.pop("profile", "paper"))
        if preset not in {"paper", "smoke"}:
            raise ValueError(f"Unknown WUTrans preset {preset!r}.")
        known = {item.name for item in fields(WUTransConfig)}
        unknown = settings.keys() - known
        if unknown:
            raise ValueError(f"Unknown WUTrans options {sorted(unknown)}.")
        config = WUTransConfig.smoke(**settings) if preset == "smoke" else WUTransConfig(**settings)
    if not isinstance(config, WUTransConfig):
        raise TypeError("Expected WUTransConfig or a parameter dictionary.")
    sizes = (
        config.ngjo_prior_steps, config.ngjo_projection_steps, config.ngjo_width,
        config.ngjo_layers, config.ngjo_fourier_features, config.ngjo_coordinate_batch,
        config.ngjo_views_per_step, config.ngjo_rays_per_view, config.ngjo_samples_per_ray,
        config.ngjo_render_chunk, config.views_per_phase, config.registration_steps,
        config.width, config.attention_heads, config.window, config.fusion_width,
    )
    if any(not isinstance(value, int) or value < 1 for value in sizes):
        raise ValueError("WUTrans iteration counts and network dimensions must be positive integers.")
    if config.width % config.attention_heads or config.num_classes < 2:
        raise ValueError("WUTrans requires width divisible by the head count and at least two classes.")
    if not np.isfinite(config.voxel_scale_mu) or config.voxel_scale_mu <= 0:
        raise ValueError("WUTrans attenuation normalization must be positive.")
    return config


@dataclass(frozen=True)
class WUTransPrior:
    """Independently acquired same-subject pCT, scanner-aligned μ volume [Z, Y, X].

    Optional spacing and centre in mm certify the already matched fitting grid.
    The acquisition ID identifies the source scan and differs from the target.
    """

    volume_mu_zyx: object
    subject_id: str
    acquisition_id: str
    spacing_zyx_mm: object = None
    center_zyx_mm: object = None


@dataclass(frozen=True)
class WUTransTrainingPair:
    """Aligned pCT, NGJO input, high-quality CBCT and integer masks for one phase.

    Volumes are [Z, Y, X] and in linear attenuation mm⁻¹. Labels are zero for
    background and 1–6 for the five pulmonary lobes and trachea in paper mode.
    Each subject belongs to the training cohort and differs from held-out IDs.
    """

    subject_id: str
    planning_mu_zyx: object
    sparse_mu_zyx: object
    reference_mu_zyx: object
    planning_labels_zyx: object
    target_labels_zyx: object


@dataclass
class NGJOPhaseResult:
    volume_mu_zyx: torch.Tensor
    pose_parameters: torch.Tensor
    row_indices: np.ndarray
    prior_loss: float
    projection_loss: float
    field_update_rms: float


def _identity(case):
    row = case.row
    subject = row.get("animal_id") or row.get("subject_id")
    acquisition = row.get("case_id")
    if not subject or not acquisition:
        raise ValueError("WUTrans requires subject and acquisition IDs on the projection case.")
    return str(subject), str(acquisition)


def _volume(values, device, name):
    result = torch.as_tensor(values, dtype=torch.float32, device=device).detach()
    if result.ndim != 3 or min(result.shape) < 1 or not torch.isfinite(result).all():
        raise ValueError(f"{name} must be a finite [Z, Y, X] physical attenuation volume.")
    return result


def _validate_prior(case, prior, device):
    if not isinstance(prior, WUTransPrior):
        raise TypeError("WUTrans requires an independent aligned planning CT through WUTransPrior.")
    subject, acquisition = _identity(case)
    if str(prior.subject_id) != subject:
        raise ValueError("The planning CT must belong to the same subject as the CBCT case.")
    if not prior.acquisition_id or str(prior.acquisition_id) == acquisition:
        raise ValueError("The planning CT must identify an independent acquisition.")
    values = _volume(prior.volume_mu_zyx, device, "Planning CT")
    if tuple(values.shape) != tuple(case.output_shape_zyx):
        raise ValueError("The planning CT must match the physical fitting grid shape.")
    for value, key in (
        (prior.spacing_zyx_mm, "voxel_spacing_zyx_mm"),
        (prior.center_zyx_mm, "center_zyx_mm"),
    ):
        if value is not None:
            coordinates = np.asarray(value, dtype=np.float64)
            if coordinates.shape != (3,) or not np.allclose(coordinates, case.geometry[key]):
                raise ValueError(f"Planning CT {key} must match the physical fitting grid.")
    return values


def _normalized_grid(shape, like):
    z, y, x = torch.meshgrid(*[
        (2 * torch.arange(n, dtype=like.dtype, device=like.device) + 1) / n - 1
        for n in shape
    ], indexing="ij")
    return torch.stack((x, y, z), dim=-1)


def _rotation_matrix(angles):
    cx, cy, cz = angles.cos().unbind(-1)
    sx, sy, sz = angles.sin().unbind(-1)
    return torch.stack((
        cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx,
        sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx,
        -sy, cy * sx, cy * cx,
    ), dim=-1).reshape(*angles.shape[:-1], 3, 3)


class NeRPField(nn.Module):
    """Continuous coordinate-to-attenuation MLP initialized by pCT samples."""

    def __init__(self, config):
        super().__init__()
        frequencies = torch.randn(3, config.ngjo_fourier_features) * config.ngjo_fourier_scale
        self.register_buffer("frequencies", frequencies)
        self.mu_scale = config.voxel_scale_mu
        self.layers = nn.ModuleList()
        fan_in = 2 * config.ngjo_fourier_features + 3
        for index in range(config.ngjo_layers):
            layer = nn.Linear(fan_in, config.ngjo_width)
            amplitude = 1 / fan_in if index == 0 else sqrt(6 / fan_in)
            with torch.no_grad():
                layer.weight.uniform_(-amplitude, amplitude)
                layer.bias.zero_()
            self.layers.append(layer)
            fan_in = config.ngjo_width
        self.output = nn.Linear(fan_in, 1)
        with torch.no_grad():
            self.output.weight.uniform_(-0.01, 0.01)
            self.output.bias.zero_()

    def forward(self, coordinates):
        phase = 2 * torch.pi * (coordinates @ self.frequencies)
        hidden = torch.cat((coordinates, phase.sin(), phase.cos()), dim=-1)
        for layer in self.layers:
            hidden = layer(hidden).sin()
        return self.output(hidden).squeeze(-1) * self.mu_scale


class NGJONet:
    """Per-phase pCT embedding and joint attenuation/pose fitting on cone-beam rays."""

    def __init__(self, case, config, device):
        self.config = _config(config)
        self.device = torch.device(device)
        self.shape = tuple(case.output_shape_zyx)
        self.detector_shape = tuple(case.geometry["nDetector"])
        bounds = grid_bounds(case.geometry)
        self.lower, self.upper = [
            torch.as_tensor(point, device=self.device, dtype=torch.float32)
            for point in bounds
        ]
        self.centre = (self.lower + self.upper) / 2
        self.grid = _normalized_grid(self.shape, self.lower).reshape(-1, 3)
        fractions = torch.arange(self.config.ngjo_samples_per_ray, device=self.device, dtype=torch.float32)
        self.fractions = (fractions + 0.5) / self.config.ngjo_samples_per_ray
        self.translation_unit_mm = float(np.mean(case.geometry["voxel_spacing_zyx_mm"]))
        self.rotation_unit_rad = float(np.deg2rad(10))

    def _new_field(self, rng):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(int(rng.integers(0, 2**31)))
            return NeRPField(self.config).to(self.device)

    def embed_prior(self, prior, rng):
        config = self.config
        field = self._new_field(rng)
        target = prior.reshape(-1)
        with torch.no_grad():
            field.output.bias.fill_(float(target.mean()) / config.voxel_scale_mu)
        optimiser = torch.optim.Adam(field.parameters(), lr=config.ngjo_prior_lr)
        running_loss = 0.0
        n = min(len(target), config.ngjo_coordinate_batch)
        for _ in range(config.ngjo_prior_steps):
            indices = torch.as_tensor(rng.choice(len(target), size=n, replace=False), device=self.device)
            field_mu = field(self.grid[indices])
            loss = F.mse_loss(field_mu / config.voxel_scale_mu, target[indices] / config.voxel_scale_mu)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            running_loss += float(loss.detach())
        return field, running_loss / config.ngjo_prior_steps

    def _select_rows(self, case, phase_label):
        rows = np.flatnonzero(np.asarray(case.state_labels) == phase_label)
        if not len(rows):
            raise ValueError(f"No measured views for WUTrans phase {phase_label!r}.")
        if len(rows) > self.config.views_per_phase:
            indices = np.linspace(0, len(rows) - 1, self.config.views_per_phase, dtype=int)
            rows = rows[indices]
        return rows

    def _project(self, field, origins, directions, lengths, pose):
        rotation = _rotation_matrix(pose[:, :3] * self.rotation_unit_rad)
        translation = pose[:, 3:].unsqueeze(1) * self.translation_unit_mm
        origins = (origins - self.centre) @ rotation.transpose(-1, -2) + self.centre + translation
        directions = directions @ rotation.transpose(-1, -2)
        near, far = ray_box_interval(origins, directions, lengths, self.lower, self.upper)
        span = far - near
        steps = near[..., None] + span[..., None] * self.fractions
        samples = origins[..., None, :] + steps[..., None] * directions[..., None, :]
        normalized = 2 * (samples - self.lower) / (self.upper - self.lower) - 1
        return field(normalized).mean(dim=-1) * span

    @torch.no_grad()
    def _render(self, field):
        return torch.cat([
            field(block) for block in self.grid.split(self.config.ngjo_render_chunk)
        ]).view(self.shape)

    def fit_phase(self, case, prior, phase_label, rng, embedding=None):
        """Fit one phase. Returned per-view poses are radians XYZ plus translation mm XYZ."""
        config = self.config
        prior = _volume(prior, self.device, "Planning CT")
        if tuple(prior.shape) != self.shape:
            raise ValueError("Planning CT and NGJO fitting grid must agree.")
        if embedding is None:
            embedding = self.embed_prior(prior, rng)
        initial, prior_loss = embedding
        field = self._new_field(rng)
        field.load_state_dict(initial.state_dict())
        rows = self._select_rows(case, phase_label)
        measured = torch.as_tensor(case.read_views(rows), dtype=torch.float32, device=self.device)
        pose = nn.Parameter(torch.zeros((len(rows), 6), device=self.device))
        optimiser = torch.optim.Adam([
            {"params": field.parameters(), "lr": config.ngjo_projection_lr},
            {"params": [pose], "lr": config.ngjo_pose_lr},
        ])
        detector_v, detector_u = self.detector_shape
        view_count = min(len(rows), config.ngjo_views_per_step)
        pixel_count = min(config.ngjo_rays_per_view, detector_v * detector_u)
        running_loss = 0.0
        for _ in range(config.ngjo_projection_steps):
            view_indices = rng.choice(len(rows), size=view_count, replace=False)
            pixels = rng.choice(detector_v * detector_u, size=pixel_count, replace=False)
            pixels_vu = np.column_stack(np.unravel_index(pixels, self.detector_shape))
            origins, directions, lengths = case.rays(rows[view_indices], pixels_vu, device=self.device)
            chosen_views = torch.as_tensor(view_indices, device=self.device)
            pixels = torch.as_tensor(pixels, device=self.device)
            predicted = self._project(field, origins, directions, lengths, pose[chosen_views])
            target = measured.flatten(1)[chosen_views[:, None], pixels[None, :]]
            loss = F.l1_loss(predicted, target)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"NGJO-Net has a nonfinite projection loss in phase {phase_label!r}.")
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            running_loss += float(loss.detach())
        with torch.no_grad():
            correction = torch.cat((
                pose[:, :3] * self.rotation_unit_rad, pose[:, 3:] * self.translation_unit_mm,
            ), dim=-1)
            squared_update = sum(
                (before - after).square().sum()
                for before, after in zip(initial.parameters(), field.parameters())
            )
            rms_update = (squared_update / sum(value.numel() for value in field.parameters())).sqrt()
        return NGJOPhaseResult(
            self._render(field), correction, rows, prior_loss,
            running_loss / config.ngjo_projection_steps, float(rms_update),
        )

    def fit_scan(self, case, prior, rng):
        embedding = self.embed_prior(prior, rng)
        return {
            label: self.fit_phase(case, prior, label, rng, embedding=embedding)
            for label in case.phase_labels
        }


def _warp(volume, flow):
    grid = _normalized_grid(volume.shape[-3:], volume)
    return F.grid_sample(
        volume, grid.unsqueeze(0) + flow.movedim(1, -1),
        mode="bilinear", padding_mode="border", align_corners=False,
    )


def _resize(volume, shape):
    return F.interpolate(volume, size=shape, mode="trilinear", align_corners=False)


def _compose(first, second):
    # Backward maps: first evaluated where second samples, plus second.
    return _warp(first, second) + second


class PerceptionBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.local = nn.Conv3d(in_channels, out_channels, 3, padding=1)
        self.context = nn.Conv3d(in_channels, out_channels, 3, dilation=2, padding=2)
        self.merge = nn.Sequential(
            nn.Conv3d(2 * out_channels, out_channels, 1),
            nn.GroupNorm(1, out_channels), nn.ReLU(),
        )

    def forward(self, inputs):
        return self.merge(torch.cat((self.local(inputs), self.context(inputs)), dim=1))


class SegCNN(nn.Module):
    def __init__(self, width, num_classes):
        super().__init__()
        channels = [width * 2 ** level for level in range(4)]
        self.stem = PerceptionBlock(1, channels[0])
        self.downsample = nn.ModuleList([
            nn.Conv3d(inp, out, 3, stride=2, padding=1)
            for inp, out in zip(channels, channels[1:])
        ])
        self.encoder = nn.ModuleList([PerceptionBlock(size, size) for size in channels[1:]])
        self.decoder = nn.ModuleList([
            PerceptionBlock(deeper + skip, skip)
            for deeper, skip in zip(reversed(channels[1:]), reversed(channels[:-1]))
        ])
        self.output = nn.Conv3d(width, num_classes, 1)

    def forward(self, image):
        features = [self.stem(image)]
        for downsample, encode in zip(self.downsample, self.encoder):
            features.append(encode(downsample(features[-1])))
        value = features.pop()
        for stage, skip in zip(self.decoder, reversed(features)):
            value = stage(torch.cat((_resize(value, skip.shape[-3:]), skip), dim=1))
        return self.output(value)


class WindowCrossAttention(nn.Module):
    """Query tokens come from one modality and key/value from the other."""

    def __init__(self, channels, heads, window):
        super().__init__()
        self.heads = heads
        self.window = window
        self.head_width = channels // heads
        self.query_norm = nn.LayerNorm(channels)
        self.context_norm = nn.LayerNorm(channels)
        self.query = nn.Linear(channels, channels)
        self.key_value = nn.Linear(channels, 2 * channels)
        self.output = nn.Linear(channels, channels)
        self.mlp_norm = nn.LayerNorm(channels)
        self.mlp = nn.Sequential(nn.Linear(channels, 2 * channels), nn.GELU(), nn.Linear(2 * channels, channels))
        positions = torch.stack(torch.meshgrid(
            *[torch.arange(window) for _ in range(3)], indexing="ij"
        )).flatten(1)
        offset = positions[:, :, None] - positions[:, None, :] + window - 1
        size = 2 * window - 1
        index = offset[0] * size ** 2 + offset[1] * size + offset[2]
        self.register_buffer("relative_index", index, persistent=False)
        self.relative_bias = nn.Parameter(torch.zeros(size ** 3, heads))
        nn.init.trunc_normal_(self.relative_bias, std=0.02)

    def _heads(self, tokens):
        return tokens.view(*tokens.shape[:-1], self.heads, self.head_width).transpose(-2, -3)

    def forward(self, query_tokens, context_tokens, key_mask):
        query = self._heads(self.query(self.query_norm(query_tokens)))
        key, value = [self._heads(item) for item in self.key_value(self.context_norm(context_tokens)).chunk(2, -1)]
        bias = self.relative_bias[self.relative_index].permute(2, 0, 1)
        logits = (query @ key.transpose(-1, -2)) / sqrt(self.head_width) + bias
        logits = logits.masked_fill(~key_mask[:, None, None], torch.finfo(logits.dtype).min)
        mixed = (logits.softmax(dim=-1) @ value).transpose(-2, -3).flatten(-2)
        features = query_tokens + self.output(mixed)
        return features + self.mlp(self.mlp_norm(features))


def _windows(volume, window):
    batch, channels, depth, height, width = volume.shape
    return volume.reshape(
        batch, channels, depth // window, window, height // window, window, width // window, window,
    ).permute(0, 2, 4, 6, 3, 5, 7, 1).reshape(-1, window ** 3, channels)


def _merge_windows(tokens, original, window):
    batch, channels, depth, height, width = original
    return tokens.reshape(
        batch, depth // window, height // window, width // window, window, window, window, channels,
    ).permute(0, 7, 1, 4, 2, 5, 3, 6).reshape(original)


class UQSA(nn.Module):
    """Bidirectional W-MCA and shifted SW-MCA with learned relative 3D positions."""

    def __init__(self, channels, heads, window):
        super().__init__()
        self.window = window
        self.block = nn.ModuleList([
            nn.ModuleList([WindowCrossAttention(channels, heads, window) for _ in range(2)])
            for _ in range(2)
        ])

    def _cross(self, moving, fixed, shifted, attention):
        window = self.window
        shape = moving.shape[-3:]
        before = [window // 2 if shifted and n > window else 0 for n in shape]
        after = [-(n + offset) % window for n, offset in zip(shape, before)]
        padding = [xy for pair in zip(reversed(before), reversed(after)) for xy in pair]
        moving_pad, fixed_pad = (F.pad(value, padding) for value in (moving, fixed))
        mask = F.pad(torch.ones_like(moving[:, :1], dtype=torch.bool), padding)
        key_mask = _windows(mask, window).squeeze(-1)
        moving_tokens, fixed_tokens = (_windows(value, window) for value in (moving_pad, fixed_pad))
        moving_tokens, fixed_tokens = (
            attention[0](moving_tokens, fixed_tokens, key_mask),
            attention[1](fixed_tokens, moving_tokens, key_mask),
        )
        slices = tuple(slice(offset, offset + n) for offset, n in zip(before, shape))
        return tuple(
            _merge_windows(value, moving_pad.shape, window)[(..., *slices)].contiguous()
            for value in (moving_tokens, fixed_tokens)
        )

    def forward(self, moving, fixed):
        moving, fixed = self._cross(moving, fixed, False, self.block[0])
        return self._cross(moving, fixed, True, self.block[1])


class ResidualConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.skip = nn.Conv3d(in_channels, out_channels, 1)
        self.body = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, 3, padding=1), nn.GroupNorm(1, out_channels), nn.ReLU(),
            nn.Conv3d(out_channels, out_channels, 3, padding=1), nn.GroupNorm(1, out_channels),
        )

    def forward(self, image):
        return F.relu(self.skip(image) + self.body(image))


class DenseDecoderBlock(nn.Module):
    """Two densely connected convolutions; four scales give the eight-layer decoder."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.first = nn.Conv3d(in_channels, out_channels, 3, padding=1)
        self.second = nn.Conv3d(in_channels + out_channels, out_channels, 3, padding=1)
        self.merge = nn.Conv3d(in_channels + 2 * out_channels, out_channels, 1)
        self.pose = nn.Conv3d(out_channels, 3, 3, padding=1)
        nn.init.normal_(self.pose.weight, std=1e-5)
        nn.init.zeros_(self.pose.bias)

    def forward(self, features):
        first = F.leaky_relu(self.first(features), 0.2)
        second = F.leaky_relu(self.second(torch.cat((features, first), dim=1)), 0.2)
        decoded = F.leaky_relu(self.merge(torch.cat((features, first, second), dim=1)), 0.2)
        return decoded, self.pose(decoded)


class RegistrationPyramid(nn.Module):
    def __init__(self, in_channels, config):
        super().__init__()
        channels = [config.width * 2 ** level for level in range(4)]
        self.stem = nn.ModuleList([ResidualConv(in_channels, channels[0]) for _ in range(2)])
        self.moving_merge, self.fixed_merge = [
            nn.ModuleList([
                nn.Conv3d(previous, size, 2, stride=2)
                for previous, size in zip(channels, channels[1:])
            ])
            for _ in range(2)
        ]
        self.attention = nn.ModuleList([
            UQSA(size, config.attention_heads, config.window) for size in channels[1:]
        ])
        deeper = [0] + channels[:0:-1]
        self.decoder = nn.ModuleList([
            DenseDecoderBlock(2 * channels[level] + previous, channels[level])
            for level, previous in zip(range(3, -1, -1), deeper)
        ])

    @staticmethod
    def _patch_merge(volume, merge):
        depth, height, width = volume.shape[-3:]
        volume = F.pad(volume, (0, width % 2, 0, height % 2, 0, depth % 2), mode="replicate")
        return merge(volume)

    def forward(self, moving, fixed):
        moving = self.stem[0](moving)
        fixed = self.stem[1](fixed)
        levels = [(moving, fixed)]
        for moving_merge, fixed_merge, attention in zip(self.moving_merge, self.fixed_merge, self.attention):
            moving = self._patch_merge(moving, moving_merge)
            fixed = self._patch_merge(fixed, fixed_merge)
            if torch.is_grad_enabled() and self.training:
                moving, fixed = checkpoint(attention, moving, fixed, use_reentrant=False)
            else:
                moving, fixed = attention(moving, fixed)
            levels.append((moving, fixed))
        flow, decoded = None, None
        for decoder, (moving, fixed) in zip(self.decoder, reversed(levels)):
            if flow is None:
                inputs = torch.cat((moving, fixed), dim=1)
            else:
                flow = _resize(flow, moving.shape[-3:])
                decoded = _resize(decoded, moving.shape[-3:])
                inputs = torch.cat((_warp(moving, flow), fixed, decoded), dim=1)
            decoded, correction = decoder(inputs)
            flow = correction if flow is None else _compose(flow, correction)
        return flow


class StructureEnhancedFeatureFusion(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.prior_features = nn.Conv3d(1, channels, 3, padding=1)
        self.current_features = nn.Conv3d(1, channels, 3, padding=1)
        self.reconstruct = nn.Conv3d(2 * channels, 1, 1)
        # Initialize two centre-copy channels as an equal-weight physical blend.
        # Other features start available to learn residual corrections.
        with torch.no_grad():
            for features in (self.prior_features, self.current_features):
                features.weight[0].zero_()
                features.bias[0].zero_()
                features.weight[0, 0, 1, 1, 1] = 1
            self.reconstruct.weight.zero_()
            self.reconstruct.weight[0, (0, channels), 0, 0, 0] = 0.5
            self.reconstruct.bias.zero_()

    def forward(self, warped_prior, sparse_cbct):
        prior = F.relu(self.prior_features(warped_prior))
        current = F.relu(self.current_features(sparse_cbct))
        return self.reconstruct(torch.cat((prior, current), dim=1))


class WUTrans(nn.Module):
    """Trainable whole-spectrum registration and SEFF fusion."""

    def __init__(self, config):
        super().__init__()
        config = _config(config)
        self.config = config
        self.segment = SegCNN(config.width, config.num_classes)
        self.high = RegistrationPyramid(config.num_classes - 1, config)
        self.low = RegistrationPyramid(1, config)
        self.fusion = StructureEnhancedFeatureFusion(config.fusion_width)
        self.training_subject_ids = ()
        self.history = []

    def registration(self, planning, sparse):
        planning_logits = self.segment(planning)
        target_logits = self.segment(sparse)
        planning_seg, target_seg = (logits.softmax(1)[:, 1:] for logits in (planning_logits, target_logits))
        planning_roi = planning * planning_seg
        target_roi = sparse * target_seg
        high_flow = self.high(planning_roi, target_roi)
        moved = _warp(planning, high_flow)
        low_flow = self.low(moved, sparse)
        return {
            "source_logits": planning_logits,
            "target_logits": target_logits,
            "target_roi": target_roi,
            "warped_roi": _warp(planning_roi, high_flow),
            "high_flow": high_flow,
            "low_flow": low_flow,
            "volume": _warp(moved, low_flow),
            "warped_seg": _warp(_warp(planning_seg, high_flow), low_flow),
        }

    def forward(self, planning, sparse):
        moved = self.registration(planning, sparse)["volume"]
        return self.fusion(moved, sparse)

    def checkpoint(self):
        """Return a weights-only payload with enough provenance to enforce held-out use."""
        if not self.training_subject_ids:
            raise ValueError("Train WUTrans on an independent labelled cohort before saving.")
        return {
            "format": "rstar-wutrans-1",
            "config": asdict(self.config),
            "training_subject_ids": self.training_subject_ids,
            "state_dict": self.state_dict(),
        }


def load_wutrans_checkpoint(path, device="cpu"):
    """Load the weights-only checkpoint from an independent labelled cohort."""
    payload = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(payload, dict) or payload.get("format") != "rstar-wutrans-1":
        raise ValueError("Unknown WUTrans checkpoint format.")
    model = WUTrans(WUTransConfig(**payload["config"])).to(device)
    model.training_subject_ids = tuple(payload["training_subject_ids"])
    if not model.training_subject_ids or not all(model.training_subject_ids):
        raise ValueError("WUTrans checkpoint is missing training-subject provenance.")
    model.load_state_dict(payload["state_dict"], strict=True)
    return model.eval()


def _mind_descriptor(image):
    depth, height, width = image.shape[-3:]
    padded = F.pad(image, (1, 1, 1, 1, 1, 1), mode="replicate")
    patch_errors = []
    for dz, dy, dx in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
        shifted = padded[..., 1 + dz : 1 + dz + depth, 1 + dy : 1 + dy + height, 1 + dx : 1 + dx + width]
        difference = F.pad((image - shifted).square(), (1, 1, 1, 1, 1, 1), mode="replicate")
        patch_errors.append(F.avg_pool3d(difference, 3, stride=1))
    distances = torch.stack(patch_errors, dim=2)
    centred = distances - distances.amin(dim=2, keepdim=True)
    local_variance = distances.mean(dim=2, keepdim=True).clamp_min(1e-6)
    return torch.exp(-centred / local_variance)


def _mind_loss(moving, fixed):
    return (_mind_descriptor(moving) - _mind_descriptor(fixed)).square().mean((0, 2, 3, 4, 5)).sum()


def _diffusion(flow):
    return sum(flow.diff(dim=axis).square().sum() for axis in (-3, -2, -1)) / flow.numel()


def _labels(values, shape, classes, device):
    data = torch.as_tensor(values, device=device).detach()
    if (tuple(data.shape) != tuple(shape) or not torch.isfinite(data).all()
            or (data < 0).any() or (data >= classes).any()):
        raise ValueError("WUTrans training labels must match the image shape and the configured class set.")
    if torch.is_floating_point(data) and not torch.equal(data, data.round()):
        raise ValueError("WUTrans training labels must contain integer class IDs.")
    return data.long()


def _pair_tensors(pair, config, device):
    if not isinstance(pair, WUTransTrainingPair) or not pair.subject_id:
        raise ValueError("Each WUTrans training pair must identify a labelled training subject.")
    planning, sparse, target = [
        _volume(values, device, name)
        for values, name in (
            (pair.planning_mu_zyx, "Training planning CT"),
            (pair.sparse_mu_zyx, "Training NGJO reconstruction"),
            (pair.reference_mu_zyx, "Training reference CBCT"),
        )
    ]
    if planning.shape != sparse.shape or planning.shape != target.shape:
        raise ValueError("All WUTrans training intensities must share an aligned physical grid.")
    planning_mask = _labels(pair.planning_labels_zyx, planning.shape, config.num_classes, device)
    target_mask = _labels(pair.target_labels_zyx, planning.shape, config.num_classes, device)
    return planning, sparse, target, planning_mask, target_mask


def _cohort_loss(model, pair, device):
    config = model.config
    planning, sparse, reference, planning_mask, target_mask = [
        item.to(device) for item in pair
    ]
    scale = config.voxel_scale_mu
    planning, sparse, reference = (value[None, None] / scale for value in (planning, sparse, reference))
    training = model.registration(planning, sparse)
    segmentation = 0.5 * (
        F.cross_entropy(training["source_logits"], planning_mask[None])
        + F.cross_entropy(training["target_logits"], target_mask[None])
    )
    high = checkpoint(
        _mind_loss, training["warped_roi"], training["target_roi"], use_reentrant=False,
    ) + config.lambda_hf * _diffusion(training["high_flow"])
    low = checkpoint(
        _mind_loss, training["volume"], sparse, use_reentrant=False,
    ) + config.lambda_lf * _diffusion(training["low_flow"])
    target_onehot = F.one_hot(target_mask, config.num_classes).movedim(-1, 0)[None, 1:].to(planning)
    warped_seg = training["warped_seg"]
    intersection = (target_onehot * warped_seg).flatten(2).sum(-1)
    mass = (target_onehot + warped_seg).flatten(2).sum(-1)
    appearance = (1 - (2 * intersection + 1e-6) / (mass + 1e-6)).mean()
    fused = model.fusion(training["volume"].detach(), sparse)
    fusion = F.mse_loss(fused, reference)
    loss = (
        low + config.lambda_hl * (high + config.lambda_dcc * appearance)
        + config.segmentation_weight * segmentation + config.fusion_weight * fusion
    )
    return loss, {"segmentation": segmentation, "high": high, "low": low, "appearance": appearance, "fusion": fusion}


def train_wutrans(training_pairs, config=None, device="cuda"):
    """Train registration and SEFF on a cohort of independent labelled phase pairs."""
    config = _config(config)
    training_pairs = tuple(training_pairs)
    if not training_pairs:
        raise ValueError("WUTrans requires an independent labelled training cohort or a verified checkpoint.")
    prepared = [_pair_tensors(pair, config, "cpu") for pair in training_pairs]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(config.seed)
        model = WUTrans(config).to(device)
    model.training_subject_ids = tuple(sorted({str(pair.subject_id) for pair in training_pairs}))
    optimizer = torch.optim.Adam(model.parameters(), lr=config.registration_lr)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=config.registration_milestones, gamma=0.5)
    rng = np.random.default_rng(config.seed)
    totals = {}
    for step in range(1, config.registration_steps + 1):
        pair = prepared[int(rng.integers(len(prepared)))]
        optimizer.zero_grad(set_to_none=True)
        loss, terms = _cohort_loss(model, pair, device)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite WUTrans cohort loss at step {step}.")
        loss.backward()
        optimizer.step()
        scheduler.step()
        for name, value in dict(terms, loss=loss).items():
            totals[name] = totals.get(name, 0.0) + float(value.detach())
    model.history.append(
        dict(step=config.registration_steps, **{
            name: value / config.registration_steps for name, value in totals.items()
        })
    )
    return model.eval()


def prepare_wutrans_pairs(
    case, prior, planning_labels_zyx, target_labels_by_phase, reference_by_phase,
    config=None, device="cuda",
):
    """Construct cohort training pairs by fitting NGJO on the cohort's raw views."""
    config = _config(config)
    subject, _ = _identity(case)
    planning = _validate_prior(case, prior, device)
    if any(label not in target_labels_by_phase or label not in reference_by_phase for label in case.phase_labels):
        raise ValueError("Cohort fitting requires a target mask and separate reference image for each phase.")
    ngjo = NGJONet(case, config, device)
    sparse = ngjo.fit_scan(case, planning, np.random.default_rng(config.seed))
    return [
        WUTransTrainingPair(
            subject, planning.detach().cpu(), sparse[label].volume_mu_zyx.cpu(),
            reference_by_phase[label], planning_labels_zyx, target_labels_by_phase[label],
        )
        for label in case.phase_labels
    ]


@dataclass
class WUTransResult:
    """Fused per-phase attenuation volumes and per-phase NGJO diagnostics."""

    acquisition_id: str
    volumes: dict
    ngjo: dict
    history: list

    def render_phase(self, case, phase_label):
        _, acquisition = _identity(case)
        if acquisition != self.acquisition_id:
            raise ValueError("This WUTrans reconstruction is bound to another acquisition.")
        if phase_label not in self.volumes:
            raise ValueError(f"No WUTrans reconstruction for phase {phase_label!r}.")
        return self.volumes[phase_label]


def fit_wutrans(case, config=None, device="cuda", *, prior, training_pairs=(), trained=None):
    """Fit target NGJO phases and infer WUTrans-MoCo in the physical fitting grid."""
    config = _config(config)
    holdout, acquisition = _identity(case)
    planning = _validate_prior(case, prior, device)
    training_pairs = tuple(training_pairs)
    if any(str(pair.subject_id) == holdout for pair in training_pairs):
        raise ValueError("WUTrans training pairs must exclude the held-out subject.")
    if trained is not None:
        if training_pairs:
            raise ValueError("Supply either WUTrans training pairs or an independent pretrained model.")
        if not isinstance(trained, WUTrans) or not trained.training_subject_ids:
            raise ValueError("WUTrans checkpoint lacks independent training-subject provenance.")
        if holdout in trained.training_subject_ids:
            raise ValueError("WUTrans weights must exclude the held-out subject.")
        trained = trained.to(device).eval()
    else:
        trained = train_wutrans(training_pairs, config, device)
    ngjo = NGJONet(case, config, device).fit_scan(case, planning, np.random.default_rng(config.seed))
    scale = trained.config.voxel_scale_mu
    with torch.no_grad():
        planning = planning[None, None] / scale
        fused = {}
        for label, phase in ngjo.items():
            result = trained(planning, phase.volume_mu_zyx[None, None] / scale)[0, 0] * scale
            if not torch.isfinite(result).all():
                raise FloatingPointError(f"WUTrans fusion produced a nonfinite volume for phase {label!r}.")
            fused[label] = result
    history = [dict(stage="cohort", **entry) for entry in trained.history]
    history.extend({
        "stage": "NGJO-Net", "phase": label, "view_count": len(result.row_indices),
        "prior_loss": result.prior_loss, "projection_loss": result.projection_loss,
        "field_update_rms": result.field_update_rms,
    } for label, result in ngjo.items())
    return WUTransResult(acquisition, fused, ngjo, history)
