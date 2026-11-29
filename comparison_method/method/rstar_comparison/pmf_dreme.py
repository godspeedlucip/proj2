"""Scan-specific PMF-STINR (doi:10.1088/1361-6560/ad46dc) and DREME (ada519).

Both consume measured cone-beam line integrals and return attenuation volumes
in the case's physical fitting grid. No phase labels participate in optimization.
The phase-output adapter averages a phase's inferred scores before warping the
reference. This adapts a time-resolved method to the phase-resolved benchmark.

The paper presets use the published stages, learning rates and loss weights.
One epoch denotes one random projection batch or coordinate batch. Choices
where the articles omit exact settings include hash finest resolutions, the
PMF-STINR control counts (using DREME's 6, 12 and 24), temporal-head ReLU,
CNN boundary padding/input scaling, and voxel-boundary extension. DREME's
scan-wide zero-mean score constraint uses a minibatch estimate during training.
"""
from dataclasses import dataclass, fields
from itertools import product
from math import ceil, prod, sqrt
from typing import Optional

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


@dataclass(frozen=True)
class _CommonConfig:
    backend: str = "tigre"
    seed: int = 2026
    batch_size: int = 32
    image_batch_size: int = 65536
    render_chunk: int = 131072
    coarse_factor: int = 2
    control_counts: tuple = (6, 12, 24)
    spatial_levels: int = 8
    spatial_log2_size: int = 23
    spatial_min_resolution: int = 16
    spatial_max_resolution: int = 512
    hash_features: int = 2
    width: int = 32


@dataclass(frozen=True)
class PMFSTINRConfig(_CommonConfig):
    """Schedule follows Sec. 2.2.4, including the Stage II substages."""

    stage_epochs: tuple = (600, 700, 100, 100, 100, 50, 3000, 1000, 1000, 200)
    temporal_levels: int = 12
    temporal_log2_size: int = 19
    temporal_min_resolution: int = 16
    temporal_max_resolution: Optional[int] = None
    tv_weight: float = 4e-4
    mbc_weight: float = 1.0

    @classmethod
    def smoke(cls, **overrides):
        options = dict(
            stage_epochs=(3,) * 10, batch_size=3, image_batch_size=144,
            spatial_levels=3, spatial_log2_size=7, spatial_min_resolution=2,
            spatial_max_resolution=8, temporal_levels=4, temporal_log2_size=7,
            temporal_min_resolution=2, temporal_max_resolution=16,
            control_counts=(4, 5, 6), width=12, render_chunk=1024,
        )
        options.update(overrides)
        return cls(**options)


@dataclass(frozen=True)
class DREMEConfig(_CommonConfig):
    """Schedule and coefficients follow Table 1 of the DREME article."""

    stage_epochs: tuple = (400, 700, 1700, 1000, 1000, 1000, 1000)
    tv_weight: float = 2e-4
    mbc_weight: float = 1.0
    zero_mean_weight: float = 1e-3
    inverse_weight: float = 1e3
    augmentation_weight: float = 1e-4

    @classmethod
    def smoke(cls, **overrides):
        options = dict(
            stage_epochs=(3,) * 7, batch_size=3, image_batch_size=144,
            spatial_levels=3, spatial_log2_size=7, spatial_min_resolution=2,
            spatial_max_resolution=8, control_counts=(4, 5, 6), width=12,
            render_chunk=1024,
        )
        options.update(overrides)
        return cls(**options)


class HashEncoding(nn.Module):
    """Multilevel Cartesian multilinear encoding using the Müller et al. hash."""

    def __init__(self, dimensions, levels, minimum, maximum, log2_size, features):
        super().__init__()
        self.resolutions = tuple(
            int(value) for value in np.geomspace(minimum, maximum, num=levels)
        )
        self.tables = nn.ParameterList()
        self.features = levels * features
        self.register_buffer(
            "corners", torch.as_tensor(list(product((0, 1), repeat=dimensions))),
            persistent=False,
        )
        self.register_buffer(
            "primes", torch.tensor((1, 2654435761, 805459861)[:dimensions]), persistent=False,
        )
        for resolution in self.resolutions:
            entries = min((resolution + 1) ** dimensions, 2 ** log2_size)
            table = torch.empty(entries, features).uniform_(-1e-4, 1e-4)
            self.tables.append(nn.Parameter(table))

    def forward(self, coordinates):
        unit = (coordinates + 1) / 2
        encoded = []
        for resolution, table in zip(self.resolutions, self.tables):
            cell = unit * resolution
            base = cell.floor()
            fractions = (cell - base).unsqueeze(-2)
            corners = base.to(torch.long).unsqueeze(-2) + self.corners
            weights = torch.where(self.corners.bool(), fractions, 1 - fractions).prod(-1)
            side = resolution + 1
            if len(table) == side ** coordinates.shape[-1]:
                index = corners[..., 0]
                for dimension in range(1, coordinates.shape[-1]):
                    index = index + corners[..., dimension] * side ** dimension
                index = index.clamp(0, len(table) - 1)
            else:
                mixed = corners * self.primes
                index = mixed[..., 0]
                for dimension in range(1, coordinates.shape[-1]):
                    index = index.bitwise_xor(mixed[..., dimension])
                index = index.remainder(len(table))
            encoded.append((F.embedding(index, table) * weights.unsqueeze(-1)).sum(-2))
        return torch.cat(encoded, dim=-1)


class Sine(nn.Module):
    def forward(self, features):
        return torch.sin(30 * features)


class SpatialINR(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hash = HashEncoding(
            3, config.spatial_levels, config.spatial_min_resolution, config.spatial_max_resolution,
            config.spatial_log2_size, config.hash_features,
        )
        self.network = nn.Sequential(
            nn.Linear(self.hash.features, config.width), Sine(),
            nn.Linear(config.width, config.width), Sine(),
            nn.Linear(config.width, 1),
        )
        with torch.no_grad():
            self.network[0].weight.uniform_(-1 / self.hash.features, 1 / self.hash.features)
            amplitude = sqrt(6 / config.width) / 30
            self.network[2].weight.uniform_(-amplitude, amplitude)
            self.network[4].weight.uniform_(-amplitude, amplitude)
            self.network[4].bias.zero_()
        self.chunk = config.render_chunk

    def forward(self, xyz):
        return self.network(self.hash(xyz)).squeeze(-1)

    def render_grid(self, xyz):
        chunks = xyz.reshape(-1, 3).split(self.chunk)
        trainable = torch.is_grad_enabled() and self.training
        rendered = [
            checkpoint(self, coords, use_reentrant=False) if trainable else self(coords)
            for coords in chunks
        ]
        return torch.cat(rendered).view(xyz.shape[:-1])


class TemporalINR(nn.Module):
    def __init__(self, config, frame_count):
        super().__init__()
        # Figure 2 has a scalar t input. Lifting t to a diagonal in a 2D hash
        # grid implements the article's bilinear interpolation for that input.
        maximum = config.temporal_max_resolution
        if maximum is None:
            maximum = max(config.temporal_min_resolution, frame_count - 1)
        self.hash = HashEncoding(
            2, config.temporal_levels, config.temporal_min_resolution, maximum,
            config.temporal_log2_size, config.hash_features,
        )
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.hash.features, config.width), nn.ReLU(),
                nn.Linear(config.width, config.width), nn.ReLU(),
                nn.Linear(config.width, config.width), nn.ReLU(),
                nn.Linear(config.width, 1),
            )
            for _ in range(9)
        ])

    def forward(self, scan_time):
        coords = (2 * scan_time.reshape(-1, 1) - 1).expand(-1, 2)
        features = self.hash(coords)
        return torch.cat([head(features) for head in self.heads], dim=-1).view(-1, 3, 3)


def _cubic_matrix(voxels, controls, like):
    # An FOV-matched grid uses voxel centres and control knots spanning [0, 1].
    positions = (torch.arange(voxels, device=like.device, dtype=like.dtype) + 0.5)
    positions = positions * ((controls - 1) / voxels)
    base = positions.floor()
    u = positions - base
    weights = torch.stack([
        (1 - u) ** 3, 4 - 6 * u.square() + 3 * u ** 3,
        1 + 3 * u + 3 * u.square() - 3 * u ** 3, u ** 3,
    ], dim=-1) / 6
    neighbors = base.long()[:, None] + torch.arange(-1, 3, device=like.device)
    matrix = like.new_zeros((voxels, controls))
    return matrix.scatter_add_(1, neighbors.clamp(0, controls - 1), weights)


class SplineMotion(nn.Module):
    """Nine cubic splines at three resolutions, in normalized FOV coordinates."""

    def __init__(self, counts):
        super().__init__()
        self.control = nn.ParameterList([
            nn.Parameter(torch.zeros(count, count, count, 3)) for count in counts
        ])
        self._matrices = {}

    def dense(self, shape, active=3):
        dense_levels = []
        for control in self.control[:active]:
            count = control.shape[0]
            key = (tuple(shape), count, control.device, control.dtype)
            if key not in self._matrices:
                self._matrices[key] = tuple(_cubic_matrix(n, count, control) for n in shape)
            z, y, x = self._matrices[key]
            level = torch.einsum("ia,abck->ibck", z, control)
            level = torch.einsum("jb,ibck->ijck", y, level)
            level = torch.einsum("lc,ijck->ijlk", x, level)
            dense_levels.append(level)
        return torch.stack(dense_levels)

    @staticmethod
    def displacement(basis, scores):
        return torch.einsum("rzyxk,rk->zyxk", basis, scores[: len(basis)])


class ProjectionEncoder(nn.Module):
    """DREME Figure 2(c): six stride-two layers, followed by flat nine-score head."""

    def __init__(self, detector_shape, scale):
        super().__init__()
        self.detector_shape = tuple(detector_shape)
        self.register_buffer("scale", torch.tensor(scale, dtype=torch.float32))
        layers = []
        channels = 1
        for out_channels in (2, 4, 8, 16, 32, 32):
            layers.extend([
                nn.Conv2d(channels, out_channels, 3, stride=2, padding=1),
                nn.BatchNorm2d(out_channels, eps=1e-5), nn.ReLU(),
            ])
            channels = out_channels
        self.features = nn.Sequential(*layers)
        v, u = (ceil(n / 64) for n in detector_shape)
        self.scores = nn.Linear(v * u * channels, 9)

    def forward(self, projections):
        if projections.ndim != 3 or tuple(projections.shape[1:]) != self.detector_shape:
            raise ValueError(f"Expected [batch, {self.detector_shape[0]}, {self.detector_shape[1]}] projections.")
        encoded = self.features(projections.unsqueeze(1) / self.scale)
        return self.scores(encoded.flatten(1)).view(-1, 3, 3)


def _voxel_grid(shape, device):
    axes = [
        (2 * torch.arange(n, device=device, dtype=torch.float32) + 1) / n - 1 for n in shape
    ]
    z, y, x = torch.meshgrid(*axes, indexing="ij")
    return torch.stack((x, y, z), dim=-1)


def _warp(reference, grid, displacement):
    return F.grid_sample(
        reference[None, None], (grid + displacement)[None],
        mode="bilinear", padding_mode="border", align_corners=False,
    )[0, 0]


def _inverse_displacement(grid, displacement):
    inverse = torch.zeros_like(displacement)
    for _ in range(3):
        inverse = -F.grid_sample(
            displacement.movedim(-1, 0)[None], (grid + inverse)[None],
            mode="bilinear", padding_mode="border", align_corners=False,
        )[0].movedim(0, -1)
    return inverse


def _tv(reference):
    return sum(reference.diff(dim=axis).abs().sum() for axis in range(3)) / reference.numel()


def _mbc_penalty(basis, normalization_ratio=1.0):
    by_axis = basis.flatten(1, -2).permute(2, 0, 1)
    gram = torch.bmm(by_axis, by_axis.transpose(1, 2))
    diagonal = gram.diagonal(dim1=-2, dim2=-1)
    unit_norm = (normalization_ratio * diagonal - 1).square().sum()
    orthogonal = gram.triu(diagonal=1).square().sum()
    return (unit_norm + orthogonal) / 9


class _DynamicVolume(nn.Module):
    def __init__(self, config, shape):
        super().__init__()
        self.spatial = SpatialINR(config)
        self.motion = SplineMotion(config.control_counts)
        self.shape_zyx = tuple(shape)
        self.history = []

    @property
    def device(self):
        return next(self.parameters()).device

    def _render_scores(self, scores):
        grid = _voxel_grid(self.shape_zyx, self.device)
        reference = self.spatial.render_grid(grid)
        basis = self.motion.dense(self.shape_zyx)
        return _warp(reference, grid, self.motion.displacement(basis, scores))

    @staticmethod
    def _phase_rows(case, phase_label):
        rows = np.flatnonzero(np.asarray(case.state_labels, dtype=str) == str(phase_label))
        if not len(rows):
            raise ValueError(f"No acquired projections carry phase label {phase_label!r}.")
        return rows


class PMFSTINRModel(_DynamicVolume):
    def __init__(self, config, shape, frame_count):
        super().__init__(config, shape)
        self.temporal = TemporalINR(config, frame_count)

    @torch.no_grad()
    def render_time(self, scan_time):
        """Render an unbinned, continuous acquisition time in [0, 1]."""
        if not 0 <= float(scan_time) <= 1:
            raise ValueError("Normalized acquisition time must lie in [0, 1].")
        time = torch.as_tensor([scan_time], dtype=torch.float32, device=self.device)
        return self._render_scores(self.temporal(time)[0])

    @torch.no_grad()
    def render_phase(self, case, phase_label):
        """Render the acquired phase's mean inferred motion in the high fitting grid."""
        rows = self._phase_rows(case, phase_label)
        time = torch.as_tensor(case.scan_time[rows], dtype=torch.float32, device=self.device)
        return self._render_scores(self.temporal(time).mean(dim=0))


class DREMEModel(_DynamicVolume):
    def __init__(self, config, shape, detector_shape, projection_scale):
        super().__init__(config, shape)
        self.encoder = ProjectionEncoder(detector_shape, projection_scale)
        self.projection_batch_size = config.batch_size

    @torch.no_grad()
    def infer_scores(self, projection):
        """Infer nine MBC coefficients from one projection at any gantry angle."""
        data = torch.as_tensor(projection, dtype=torch.float32, device=self.device)
        if data.ndim != 2:
            raise ValueError("Single-projection inference expects detector pixels shaped [V, U].")
        return self.encoder(data[None])[0]

    @torch.no_grad()
    def render_projection(self, projection):
        """Render the instantaneous attenuation volume from one cone-beam projection."""
        return self._render_scores(self.infer_scores(projection))

    @torch.no_grad()
    def motion_from_projection(self, projection):
        """Return the backward DVF [Z, Y, X, 3] in normalized xyz FOV units."""
        basis = self.motion.dense(self.shape_zyx)
        return self.motion.displacement(basis, self.infer_scores(projection))

    @torch.no_grad()
    def render_phase(self, case, phase_label):
        """Render a phase from individual measured views' inferred motion scores."""
        rows = self._phase_rows(case, phase_label)
        scores = []
        for start in range(0, len(rows), self.projection_batch_size):
            batch = rows[start : start + self.projection_batch_size]
            scores.append(self.encoder(_views(case, batch, self.device)))
        return self._render_scores(torch.cat(scores).mean(dim=0))


@dataclass(frozen=True)
class _Stage:
    name: str
    mode: str
    spatial_lr: float = 0.0
    score_lr: float = 0.0
    spline_lr: float = 0.0
    high: bool = False
    active: int = 0
    train_level: Optional[int] = None
    tv: bool = False
    mbc: bool = False
    augment: str = ""


_PMF_STAGES = (
    _Stage("I-a", "image", 4e-4),
    _Stage("I-b", "static", 4e-5, tv=True),
    _Stage("II-coarse", "dynamic", score_lr=2e-3, spline_lr=2e-3, active=1, train_level=0, mbc=True),
    _Stage("II-middle", "dynamic", score_lr=2e-3, spline_lr=2e-3, active=2, train_level=1, mbc=True),
    _Stage("II-fine", "dynamic", score_lr=2e-3, spline_lr=2e-3, active=3, train_level=2, mbc=True),
    _Stage("II-refine", "dynamic", score_lr=2e-3, spline_lr=2e-3, active=3, mbc=True),
    _Stage("III", "dynamic", 1e-5, 2e-3, 2e-3, active=3, tv=True, mbc=True),
    _Stage("IV-a", "image", 1e-3, high=True),
    _Stage("IV-b", "dynamic", 4e-4, high=True, active=3, tv=True),
    _Stage("V", "dynamic", 1e-4, 1e-4, 1e-4, high=True, active=3, tv=True, mbc=True),
)

_DREME_STAGES = (
    _Stage("I-a", "image", 4e-4),
    _Stage("I-b", "static", 4e-5, tv=True),
    _Stage("I-c", "dynamic", 1e-5, 1e-3, 1e-3, active=3, tv=True, mbc=True),
    _Stage("II-a", "image", 1e-3, high=True),
    _Stage("II-b", "dynamic", 4e-4, high=True, active=3, tv=True, augment="angle"),
    _Stage("II-c", "dynamic", 1e-4, 1e-4, 1e-4, high=True, active=3, tv=True, mbc=True, augment="angle"),
    _Stage("II-d", "augmentation", score_lr=1e-4, high=True, active=3, augment="deform"),
)


def _configure(config, cls, stages):
    if config is None:
        config = cls()
    elif isinstance(config, dict):
        options = dict(config)
        preset = options.pop("preset", options.pop("profile", "paper"))
        if preset not in {"paper", "smoke"}:
            raise ValueError(f"Unknown {cls.__name__} preset {preset!r}.")
        known = {item.name for item in fields(cls)}
        unknown = options.keys() - known
        if unknown:
            raise ValueError(f"Unknown {cls.__name__} options {sorted(unknown)}.")
        config = cls.smoke(**options) if preset == "smoke" else cls(**options)
    if not isinstance(config, cls):
        raise TypeError(f"Expected {cls.__name__} or a parameter dictionary.")
    if len(config.stage_epochs) != len(stages) or any(n < 1 for n in config.stage_epochs):
        raise ValueError(f"{cls.__name__} needs {len(stages)} positive stage epoch counts.")
    if len(config.control_counts) != 3 or any(n < 4 for n in config.control_counts):
        raise ValueError("Three cubic spline grids with at least four control knots are required.")
    if min(config.batch_size, config.image_batch_size, config.render_chunk, config.coarse_factor) < 1:
        raise ValueError("Batch sizes, chunk size and coarse factor must be positive.")
    return config


def _stage_optimizer(model, stage):
    model.train()
    score_model = model.temporal if isinstance(model, PMFSTINRModel) else model.encoder
    score_model.train(stage.score_lr > 0)
    model.spatial.train(stage.spatial_lr > 0)
    groups = []
    for module, lr in ((model.spatial, stage.spatial_lr), (score_model, stage.score_lr)):
        module.requires_grad_(lr > 0)
        if lr > 0:
            groups.append({"params": module.parameters(), "lr": lr})
    for level, controls in enumerate(model.motion.control):
        train = stage.spline_lr > 0 and (stage.train_level is None or stage.train_level == level)
        controls.requires_grad_(train)
        if train:
            groups.append({"params": [controls], "lr": stage.spline_lr})
    return torch.optim.Adam(groups)


def _views(case, rows, device):
    return torch.as_tensor(case.read_views(rows), dtype=torch.float32, device=device)


def _random_rows(case, rng, batch_size):
    count = len(case.angles_rad)
    return rng.choice(count, size=min(batch_size, count), replace=False)


def _augment_scores(scores, rng, deform):
    if not deform:
        return scores.detach()
    shared = rng.uniform(0.6, 2.0, size=(len(scores), 1, 1))
    per_coefficient = rng.uniform(0.8, 1.2, size=scores.shape)
    return scores.detach() * scores.new_tensor(shared * per_coefficient)


def _dynamic_loss(case, config, reference, grid, basis, scores, rows, measured, consistency):
    def compute(ref, motion, coefficients, row, target):
        displacement = SplineMotion.displacement(motion, coefficients)
        dynamic = _warp(ref, grid, displacement)
        simulated = case.project(dynamic, [row], backend=config.backend)[0]
        error = F.mse_loss(simulated, target)
        if not consistency:
            return error, error.new_zeros(())
        recovered = _warp(dynamic, grid, _inverse_displacement(grid, displacement))
        return error, F.mse_loss(recovered, ref)

    losses = [
        checkpoint(
            compute, reference, basis, score, int(row), target,
            use_reentrant=False,
        )
        for score, row, target in zip(scores, rows, measured)
    ]
    return tuple(torch.stack(values).mean() for values in zip(*losses))


def _dreme_augmentation(model, case, config, stage, grid, reference, basis, scores, rng):
    targets = _augment_scores(scores, rng, deform=stage.augment == "deform")
    angles = rng.uniform(0, 2 * np.pi, size=len(targets))

    def project(ref, motion, score, angle):
        dynamic = _warp(ref, grid, SplineMotion.displacement(motion, score))
        return case.project_angles(dynamic, [angle], backend=config.backend)[0]

    # Table 1 puts angle augmentation in II-b while encoder and splines are
    # frozen. Gradients then reach the trainable spatial INR through the DRR.
    # In II-c/II-d use the synthetic images as input to train the encoder.
    if stage.score_lr:
        with torch.no_grad():
            synthetic = torch.stack([
                project(reference, basis, score, angle) for score, angle in zip(targets, angles)
            ])
    else:
        synthetic = torch.stack([
            checkpoint(project, reference, basis, score, angle, use_reentrant=False)
            for score, angle in zip(targets, angles)
        ])
    return F.mse_loss(model.encoder(synthetic), targets)


def _teacher_scores(model, case, config):
    model.encoder.eval()
    with torch.no_grad():
        all_rows = np.arange(len(case.angles_rad))
        return torch.cat([
            model.encoder(_views(case, all_rows[start : start + config.batch_size], model.device))
            for start in range(0, len(all_rows), config.batch_size)
        ])


def _image_terms(model, config, rng, grid, target):
    n = target.numel()
    if n <= config.image_batch_size:
        prediction = model.spatial.render_grid(grid)
    else:
        ids = torch.as_tensor(
            rng.choice(n, size=config.image_batch_size, replace=False), device=grid.device,
        )
        prediction = model.spatial(grid.reshape(-1, 3)[ids])
        target = target.reshape(-1)[ids]
    return {"image": F.mse_loss(prediction, target)}


def _projection_terms(case, model, config, stage, grid, rng, motion_scale, teacher):
    rows = _random_rows(case, rng, config.batch_size)
    measured = _views(case, rows, model.device) if teacher is None else None
    reference = model.spatial.render_grid(grid)
    terms = {}
    if stage.mode == "static":
        terms["projection"] = F.mse_loss(case.project(reference, rows, backend=config.backend), measured)
    use_dreme = isinstance(model, DREMEModel)
    if stage.active:
        basis = model.motion.dense(grid.shape[:-1], active=stage.active)
        if not use_dreme:
            time = torch.as_tensor(case.scan_time[rows], dtype=torch.float32, device=model.device)
            scores = model.temporal(time)
        else:
            scores = model.encoder(measured) if teacher is None else teacher[rows]
        if stage.mode == "dynamic":
            consistency = use_dreme and stage.mbc
            terms["projection"], inverse_error = _dynamic_loss(
                case, config, reference, grid, basis, scores, rows, measured, consistency,
            )
            if consistency:
                terms["self_consistency"] = inverse_error
                terms["zero_mean"] = scores.mean(dim=0).square().mean()
        if stage.mbc:
            terms["mbc"] = _mbc_penalty(basis, motion_scale)
        if stage.augment:
            terms["augmentation"] = _dreme_augmentation(
                model, case, config, stage, grid, reference, basis, scores, rng,
            )
    if stage.tv:
        terms["tv"] = _tv(reference)
    return terms


def _fit(case, model, config, stages):
    low_shape = tuple(max(1, ceil(n / config.coarse_factor)) for n in model.shape_zyx)
    low_grid = _voxel_grid(low_shape, model.device)
    high_grid = _voxel_grid(model.shape_zyx, model.device)
    target = torch.as_tensor(case.initial_fdk(shape_zyx=low_shape), dtype=torch.float32, device=model.device)
    if tuple(target.shape) != low_shape:
        raise ValueError(f"Expected the coarse FDK volume to have shape {low_shape}.")
    rng = np.random.default_rng(config.seed)
    weights = {"image": 1.0, "projection": 1.0, "tv": config.tv_weight, "mbc": config.mbc_weight}
    is_dreme = isinstance(model, DREMEModel)
    if is_dreme:
        weights.update(
            self_consistency=config.inverse_weight, zero_mean=config.zero_mean_weight,
            augmentation=config.augmentation_weight,
        )
    for stage, epochs in zip(stages, config.stage_epochs):
        teacher = _teacher_scores(model, case, config) if stage.augment == "deform" else None
        optimizer = _stage_optimizer(model, stage)
        grid = high_grid if stage.high else low_grid
        if stage.mode == "image" and stage.high:
            with torch.no_grad():
                low_reference = model.spatial.render_grid(low_grid)
                target = F.interpolate(
                    low_reference[None, None], size=model.shape_zyx,
                    mode="trilinear", align_corners=False,
                )[0, 0]
        # PMF-STINR Eq. (12): rescale the high-grid diagonal norm by voxel ratio.
        motion_scale = prod(low_shape) / prod(model.shape_zyx) if stage.high and not is_dreme else 1.0
        totals = {}
        # With one sample and 1x1 feature maps, batch statistics are undefined.
        # Preserve learned/default running statistics for this small-data edge case.
        if is_dreme and stage.score_lr and min(len(case.angles_rad), config.batch_size) == 1:
            for module in model.encoder.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.eval()
        for _ in range(epochs):
            optimizer.zero_grad(set_to_none=True)
            if stage.mode == "image":
                terms = _image_terms(model, config, rng, grid, target)
            else:
                terms = _projection_terms(case, model, config, stage, grid, rng, motion_scale, teacher)
            loss = sum(weights[name] * value for name, value in terms.items())
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite {stage.name} loss in {type(model).__name__}.")
            loss.backward()
            optimizer.step()
            for name, value in terms.items():
                totals[name] = totals.get(name, 0.0) + float(value.detach())
        average = {name: value / epochs for name, value in totals.items()}
        model.history.append({
            "stage": stage.name,
            "steps": epochs,
            "shape_zyx": tuple(grid.shape[:-1]),
            "terms": average,
            "loss": sum(weights[name] * value for name, value in average.items()),
        })
    return model.eval()


def fit_pmf_stinr(case, config=None, device="cuda"):
    """Fit PMF-STINR using acquisition time, then render via render_time/render_phase."""
    config = _configure(config, PMFSTINRConfig, _PMF_STAGES)
    time = np.asarray(case.scan_time, dtype=np.float64)
    if time.shape != (len(case.angles_rad),) or not np.all((time >= 0) & (time <= 1)):
        raise ValueError("PMF-STINR requires one normalized [0, 1] time per acquired view.")
    if not len(time):
        raise ValueError("PMF-STINR requires an acquired scan.")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(config.seed)
        model = PMFSTINRModel(config, case.output_shape_zyx, len(time)).to(device)
    return _fit(case, model, config, _PMF_STAGES)


def fit_dreme(case, config=None, device="cuda"):
    """Fit DREME from measured views and retain its arbitrary-angle single-view encoder."""
    config = _configure(config, DREMEConfig, _DREME_STAGES)
    if not len(case.angles_rad):
        raise ValueError("DREME requires an acquired scan.")
    rows = np.linspace(0, len(case.angles_rad) - 1, min(len(case.angles_rad), 16), dtype=int)
    example_views = case.read_views(rows)
    projection_scale = max(float(np.sqrt(np.square(example_views, dtype=np.float64).mean())), 1e-6)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(config.seed)
        model = DREMEModel(config, case.output_shape_zyx, example_views.shape[1:], projection_scale).to(device)
    return _fit(case, model, config, _DREME_STAGES)
