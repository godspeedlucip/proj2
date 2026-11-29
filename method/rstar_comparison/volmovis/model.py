"""Projection-only VolMoVis reconstruction for the RSTAR acquisition protocol.

Deng and Kaufman, IEEE TVCG 32(1), 912-921, 2026.
https://doi.org/10.1109/TVCG.2025.3634648
"""

from dataclasses import dataclass, replace
from itertools import combinations
from math import log, prod
from typing import Optional

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class VolMoVisConfig:
    """Paper architecture and training budget from Sections 3 and 4.2."""

    spatial_resolution_xyz: tuple = (160, 160, 130)
    temporal_resolution: int = 30
    reference_channels: int = 32
    deformation_channels: int = 12
    hidden_channels: int = 32
    hidden_layers: int = 4
    deformation_scales: tuple = (1.0,)
    reference_epochs: int = 2000
    deformation_epochs: int = 400
    joint_epochs: int = 800
    patch_size: int = 32
    samples_per_ray: int = 196
    learning_rate: float = 1e-4
    dssim_weight: float = 0.1
    tv_weight: float = 1e-4
    steps_per_epoch: Optional[int] = None
    reference_phase_label: Optional[int] = None
    attenuation_scale: float = 0.02
    chunk_points: int = 262144
    seed: int = 0

    def __post_init__(self):
        if len(self.spatial_resolution_xyz) != 3 or min(self.spatial_resolution_xyz) < 2:
            raise ValueError("spatial plane resolutions must be three integers of at least two")
        sizes = (self.temporal_resolution, self.reference_channels, self.deformation_channels,
                 self.hidden_channels, self.hidden_layers, self.patch_size, self.samples_per_ray,
                 self.chunk_points)
        if min(sizes) < 1 or self.temporal_resolution < 2:
            raise ValueError("feature, network, and sampling sizes must be positive")
        if not self.deformation_scales or any(scale <= 0 for scale in self.deformation_scales):
            raise ValueError("deformation_scales must contain at least one positive factor")
        stages = self.reference_epochs, self.deformation_epochs, self.joint_epochs
        if min(stages) < 0 or sum(stages) == 0:
            raise ValueError("training requires at least one epoch")
        if self.steps_per_epoch is not None and self.steps_per_epoch < 1:
            raise ValueError("steps_per_epoch must be positive")
        if min(self.learning_rate, self.attenuation_scale) <= 0:
            raise ValueError("learning_rate and attenuation_scale must be positive")
        if min(self.dssim_weight, self.tv_weight) < 0:
            raise ValueError("loss weights must be nonnegative")

    @classmethod
    def smoke(cls, **overrides):
        config = cls(
            spatial_resolution_xyz=(8, 8, 6), temporal_resolution=4,
            reference_channels=4, deformation_channels=3, hidden_channels=8, hidden_layers=2,
            reference_epochs=1, deformation_epochs=1, joint_epochs=1,
            patch_size=3, samples_per_ray=8, steps_per_epoch=1, chunk_points=16384,
        )
        return replace(config, **overrides)


class FactorizedPlanes(nn.Module):
    """Bilinear interpolation and channelwise plane products (Eqs. 5 and 7)."""

    def __init__(self, resolutions, channels, scales=(1.0,)):
        super().__init__()
        self.axes = tuple(combinations(range(len(resolutions)), 2))
        self.levels = nn.ModuleList()
        for scale in scales:
            # Spatial scales share the temporal grid resolution.
            sizes = [max(2, round(n * scale)) for n in resolutions[:3]]
            sizes += list(resolutions[3:])
            planes = nn.ParameterList()
            for a, b in self.axes:
                grid = torch.empty(1, channels, sizes[b], sizes[a])
                if b == 3:
                    grid.fill_(1.0)
                else:
                    grid.uniform_(0.5, 1.5)
                planes.append(nn.Parameter(grid))
            self.levels.append(planes)

    def forward(self, points):
        features = []
        for planes in self.levels:
            product = None
            for plane, (a, b) in zip(planes, self.axes):
                projected = points[:, [a, b]].reshape(1, 1, -1, 2)
                sampled = F.grid_sample(plane, projected, mode="bilinear",
                                        padding_mode="border", align_corners=False)[0, :, 0].T
                product = sampled if product is None else product * sampled
            features.append(product)
        return torch.cat(features, dim=-1)

    def total_variation(self):
        terms = []
        for planes in self.levels:
            for plane in planes:
                terms.append((plane[..., 1:, :] - plane[..., :-1, :]).abs().mean())
                terms.append((plane[..., :, 1:] - plane[..., :, :-1]).abs().mean())
        return torch.stack(terms).mean()


def _mlp(input_channels, output_channels, config):
    layers = []
    channels = input_channels
    for _ in range(config.hidden_layers):
        layers.extend((nn.Linear(channels, config.hidden_channels), nn.ReLU()))
        channels = config.hidden_channels
    layers.append(nn.Linear(channels, output_channels))
    return nn.Sequential(*layers)


def _grid_points(start, stop, shape_zyx, prototype):
    nz, ny, nx = shape_zyx
    indices = torch.arange(start, stop, device=prototype.device)
    z = indices // (ny * nx)
    y = (indices // nx) % ny
    x = indices % nx
    xyz = torch.stack((x, y, z), dim=-1).to(dtype=prototype.dtype)
    return 2 * (xyz + 0.5) / prototype.new_tensor((nx, ny, nz)) - 1


@dataclass
class VolMoVisFrame:
    volume: Tensor
    mask: Optional[Tensor] = None
    displacement_xyz_normalized: Optional[Tensor] = None


class VolMoVis(nn.Module):
    """A static tri-plane INR and respiratory-phase-conditioned backward HexPlane DVF."""

    def __init__(self, config=VolMoVisConfig()):
        super().__init__()
        self.config = config
        spatial = tuple(config.spatial_resolution_xyz)
        self.reference_encoder = FactorizedPlanes(spatial, config.reference_channels)
        self.deformation_encoder = FactorizedPlanes(
            spatial + (config.temporal_resolution,),
            config.deformation_channels, config.deformation_scales,
        )
        self.reference_head = _mlp(config.reference_channels, 1, config)
        self.deformation_head = _mlp(
            config.deformation_channels * len(config.deformation_scales), 3, config,
        )
        nn.init.zeros_(self.reference_head[-1].bias)
        nn.init.normal_(self.reference_head[-1].weight, std=0.01)
        nn.init.zeros_(self.deformation_head[-1].bias)
        nn.init.zeros_(self.deformation_head[-1].weight)
        self.register_buffer("_reference_cache", None, persistent=False)
        self.history = []

    def train(self, mode=True):
        if mode:
            self._reference_cache = None
        return super().train(mode)

    def load_state_dict(self, *args, **kwargs):
        self._reference_cache = None
        return super().load_state_dict(*args, **kwargs)

    def reference(self, points_xyz):
        """Query attenuation at normalized reference points."""
        value = self.reference_head(self.reference_encoder(points_xyz)).squeeze(-1)
        attenuation = F.softplus(value) * (self.config.attenuation_scale / log(2))
        return attenuation * (points_xyz.abs() <= 1).all(dim=-1)

    def displacement(self, points_xyz, phase):
        """Predict a normalized XYZ displacement from moving to reference coordinates."""
        phase = torch.as_tensor(phase, device=points_xyz.device, dtype=points_xyz.dtype)
        phase = phase.broadcast_to((len(points_xyz),)).unsqueeze(-1)
        encoded = self.deformation_encoder(torch.cat((points_xyz, 2 * phase - 1), dim=-1))
        return self.deformation_head(encoded)

    def forward(self, points_xyz, phase=None):
        if phase is not None:
            points_xyz = points_xyz + self.displacement(points_xyz, phase)
        return self.reference(points_xyz)

    @torch.no_grad()
    def render_reference(self, shape_zyx, chunk_points=None):
        """Sample a static reference volume that can be annotated once and reused."""
        shape = tuple(shape_zyx)
        if len(shape) != 3 or min(shape) < 1:
            raise ValueError("reference shape must contain three positive dimensions")
        if self._reference_cache is not None and tuple(self._reference_cache.shape) == shape:
            return self._reference_cache
        chunk_points = self.config.chunk_points if chunk_points is None else chunk_points
        if chunk_points < 1:
            raise ValueError("chunk_points must be positive")
        parameter = next(self.parameters())
        count = prod(shape)
        result = parameter.new_empty(count)
        for start in range(0, count, chunk_points):
            stop = min(start + chunk_points, count)
            result[start:stop] = self.reference(_grid_points(start, stop, shape, parameter))
        result = result.reshape(shape)
        if not self.training:
            self._reference_cache = result
        return result

    @torch.no_grad()
    def render_dynamic(
        self, phase, shape_zyx=None, *, reference_volume=None, reference_mask=None,
        return_displacement=False, chunk_points=None,
    ):
        """Warp cached reference intensities and optional labels with the same DVF.

        The phase is scalar and normalized to [0, 1]. Pass a reference mask annotated
        on the same ZYX grid. The optional field is ZYX3 in normalized XYZ units.
        """
        phase = float(phase)
        if not 0.0 <= phase <= 1.0:
            raise ValueError("respiratory phase must be in [0, 1]")
        if shape_zyx is None and reference_volume is None:
            raise ValueError("provide an output shape or a reference volume")
        chunk_points = self.config.chunk_points if chunk_points is None else chunk_points
        if chunk_points < 1:
            raise ValueError("chunk_points must be positive")
        parameter = next(self.parameters())
        if reference_volume is None:
            reference_volume = self.render_reference(shape_zyx, chunk_points)
        reference = torch.as_tensor(reference_volume, device=parameter.device, dtype=parameter.dtype)
        shape = tuple(reference.shape)
        if len(shape) != 3 or min(shape) < 1 or (shape_zyx is not None and shape != tuple(shape_zyx)):
            raise ValueError("reference volume must match the ZYX output shape")
        count = prod(shape)
        volume = parameter.new_empty(count)
        mask = None
        if reference_mask is not None:
            labels = torch.as_tensor(reference_mask, device=parameter.device)
            if tuple(labels.shape) != shape:
                raise ValueError("reference mask must match the ZYX reference volume")
            mask = labels.new_empty(count)
            xyz_size = parameter.new_tensor(shape[::-1])
        field = parameter.new_empty((count, 3)) if return_displacement else None
        for start in range(0, count, chunk_points):
            stop = min(start + chunk_points, count)
            points = _grid_points(start, stop, shape, parameter)
            displacement = self.displacement(points, phase)
            warped = points + displacement
            values = F.grid_sample(reference[None, None], warped.reshape(1, 1, 1, -1, 3),
                                   mode="bilinear", padding_mode="zeros", align_corners=False)
            volume[start:stop] = values.flatten()
            if mask is not None:
                nearest = ((warped + 1) * xyz_size / 2 - 0.5).round()
                valid = ((nearest >= 0) & (nearest < xyz_size)).all(dim=-1)
                # Integer indexing preserves discrete labels and their original dtype.
                x, y, z = nearest.clamp(min=0).minimum(xyz_size - 1).long().unbind(-1)
                mask[start:stop] = torch.where(valid, labels[z, y, x], labels.new_zeros(()))
            if field is not None:
                field[start:stop] = displacement
        return VolMoVisFrame(
            volume.reshape(shape),
            mask.reshape(shape) if mask is not None else None,
            field.reshape(*shape, 3) if field is not None else None,
        )

    def render_phase(self, case, phase_label):
        """Render a phase label on the fitting grid."""
        if phase_label not in case.phase_labels:
            raise ValueError(f"unknown phase label {phase_label}")
        selected = np.asarray(case.state_labels) == phase_label
        if np.any(selected):
            phase = float(np.asarray(case.phase_time)[selected].mean())
        else:
            phase = case.phase_value(phase_label)
        return self.render_dynamic(phase, case.output_shape_zyx).volume


def sample_rays(origins, directions, lengths, geometry, samples_per_ray, generator):
    """Return normalized XYZ sample positions and physical (mm) Eq. 11 intervals."""
    from ..acquisition import grid_bounds, ray_box_interval

    lower, upper = (origins.new_tensor(bound) for bound in grid_bounds(geometry))
    near, far = ray_box_interval(origins, directions, lengths, lower, upper)
    if generator is None:
        jitter = 0.5
    else:
        jitter = torch.rand((*near.shape, samples_per_ray), device=near.device,
                            dtype=near.dtype, generator=generator)
    strata = torch.arange(samples_per_ray, device=near.device, dtype=near.dtype)
    distance = near[..., None] + (far - near)[..., None] * (strata + jitter) / samples_per_ray
    xyz = origins[..., None, :] + distance[..., None] * directions[..., None, :]
    normalized = 2 * (xyz - lower) / (upper - lower) - 1
    # The ray exit provides the last endpoint for the forward interval in Eq. 11.
    widths = torch.diff(torch.cat((distance, far[..., None]), dim=-1), dim=-1)
    return normalized, widths


def projection_loss(line_integrals, target_integrals):
    """MSE and D-SSIM in normalized transmission units (I/I0 = exp(-A))."""
    prediction = torch.exp(-line_integrals)
    target = torch.exp(-target_integrals)
    mse = F.mse_loss(prediction, target)
    size = min(11, *prediction.shape[-2:])
    size -= (size + 1) % 2
    coordinate = torch.arange(size, dtype=prediction.dtype, device=prediction.device) - size // 2
    kernel = torch.exp(-coordinate.square() / (2 * 1.5 ** 2))
    kernel = kernel / kernel.sum()
    window = torch.outer(kernel, kernel)[None, None]
    statistics = torch.cat((prediction, target, prediction.square(), target.square(),
                            (prediction - target).square()), dim=0)
    mu_pred, mu_target, second_pred, second_target, second_error = F.conv2d(
        statistics, window
    ).chunk(5, dim=0)
    var_pred = (second_pred - mu_pred.square()).clamp_min(0.0)
    var_target = (second_target - mu_target.square()).clamp_min(0.0)
    mean_error_squared = (mu_pred - mu_target).square()
    var_error = (second_error - mean_error_squared).clamp_min(0.0)
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    luminance = 1 - mean_error_squared / (mu_pred.square() + mu_target.square() + c1)
    # Var(P - T) = Var(P) + Var(T) - 2 Cov(P, T). Computing the
    # difference moment directly keeps the dissimilarity zero at equality.
    contrast_structure = 1 - var_error / (var_pred + var_target + c2)
    dssim = (1 - (luminance * contrast_structure).clamp(-1.0, 1.0).mean()) / 2
    return mse, dssim


def _patch_bounds(rows, cols, patch_size, rng):
    top = int(rng.integers(rows - patch_size + 1))
    left = int(rng.integers(cols - patch_size + 1))
    v, u = np.mgrid[top:top + patch_size, left:left + patch_size]
    return top, left, np.stack((v.ravel(), u.ravel()), axis=-1)


def fit_volmovis(case, config=None, device="cpu"):
    """Fit reference-only, deformation-only, then both networks on measured rays."""
    config = config or VolMoVisConfig()
    device = torch.device(device)
    patch = config.patch_size
    rows, cols = (int(n) for n in case.geometry["nDetector"])
    if patch > min(rows, cols):
        raise ValueError("patch_size exceeds detector dimensions")
    full_scan = np.arange(len(case.angles_rad))
    if not len(full_scan) or not len(case.phase_labels):
        raise ValueError("VolMoVis requires at least one view and one phase label")
    ref_label = config.reference_phase_label
    if ref_label is None:
        ref_label = case.phase_labels[0]
    reference_views = full_scan[np.asarray(case.state_labels) == ref_label]
    if config.reference_epochs and not len(reference_views):
        raise ValueError(f"no projections available for reference phase label {ref_label}")
    phases = np.asarray(case.phase_time)
    if len(phases) != len(full_scan) or not np.all((0 <= phases) & (phases <= 1)):
        raise ValueError("projection phase times must provide one value in [0, 1] per view")

    rng = np.random.default_rng(config.seed)
    ray_rng = torch.Generator(device=device).manual_seed(config.seed)
    # The model is initialized on CPU and moved without changing the caller's RNG.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(config.seed)
        model = VolMoVis(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    ref_modules = model.reference_encoder, model.reference_head
    def_modules = model.deformation_encoder, model.deformation_head
    stages = (
        ("reference", config.reference_epochs, reference_views, True, False),
        ("deformation", config.deformation_epochs, full_scan, False, True),
        ("joint", config.joint_epochs, full_scan, True, True),
    )
    for name, epochs, views, update_ref, update_def in stages:
        if not epochs:
            continue
        for module in ref_modules:
            module.requires_grad_(update_ref)
        for module in def_modules:
            module.requires_grad_(update_def)
        steps = 0
        totals = torch.zeros(4, device=device)
        for _ in range(epochs):
            sampling = rng.permutation(views)
            if config.steps_per_epoch is not None:
                sampling = sampling[:config.steps_per_epoch]
            for row in sampling:
                top, left, pixels = _patch_bounds(rows, cols, patch, rng)
                target = case.read_views([int(row)])[:, top:top + patch, left:left + patch]
                target = torch.as_tensor(target, dtype=torch.float32, device=device).unsqueeze(1)
                origins, directions, lengths = case.rays([int(row)], pixels, device=device)
                points, widths = sample_rays(
                    origins, directions, lengths, case.geometry, config.samples_per_ray, ray_rng,
                )
                phase = float(phases[row]) if update_def else None
                density = model(points.reshape(-1, 3), phase).reshape_as(widths)
                estimate = (density * widths).sum(dim=-1).reshape_as(target)
                mse, dssim = projection_loss(estimate, target)
                tv = estimate.new_zeros(())
                if config.tv_weight:
                    # The paper gives a TV weight without a domain. Penalize differences
                    # on the active feature planes, including spatial and time axes.
                    if update_ref:
                        tv = tv + model.reference_encoder.total_variation()
                    if update_def:
                        tv = tv + model.deformation_encoder.total_variation()
                loss = mse + config.dssim_weight * dssim + config.tv_weight * tv
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                totals += torch.stack((loss, mse, dssim, tv)).detach()
                steps += 1
        means = (totals / steps).cpu().tolist()
        if not np.all(np.isfinite(means)):
            raise FloatingPointError(f"VolMoVis produced a non-finite {name} training loss")
        model.history.append(
            dict(stage=name, epochs=epochs, steps=steps, objective=means[0],
                 mse=means[1], dssim=means[2], tv=means[3])
        )
    model.requires_grad_(True)
    return model.eval()
