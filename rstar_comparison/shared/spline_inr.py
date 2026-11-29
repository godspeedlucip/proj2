"""Shared hash encoding, cubic motion basis and stage optimizer."""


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


def _stage_optimizer(model, stage, score_model):
    model.train()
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


def _fit(case, model, config, stages, score_model, projection_terms, *,
         extra_weights=None, teacher_scores=None, rescale_mbc=False):
    low_shape = tuple(max(1, ceil(n / config.coarse_factor)) for n in model.shape_zyx)
    low_grid = _voxel_grid(low_shape, model.device)
    high_grid = _voxel_grid(model.shape_zyx, model.device)
    target = torch.as_tensor(case.initial_fdk(shape_zyx=low_shape), dtype=torch.float32, device=model.device)
    if tuple(target.shape) != low_shape:
        raise ValueError(f"Expected the coarse FDK volume to have shape {low_shape}.")
    rng = np.random.default_rng(config.seed)
    weights = {"image": 1.0, "projection": 1.0, "tv": config.tv_weight, "mbc": config.mbc_weight}
    if extra_weights:
        weights.update(extra_weights)
    for stage, epochs in zip(stages, config.stage_epochs):
        teacher = teacher_scores(model, case, config) if teacher_scores and stage.augment == "deform" else None
        optimizer = _stage_optimizer(model, stage, score_model)
        grid = high_grid if stage.high else low_grid
        if stage.mode == "image" and stage.high:
            with torch.no_grad():
                low_reference = model.spatial.render_grid(low_grid)
                target = F.interpolate(
                    low_reference[None, None], size=model.shape_zyx,
                    mode="trilinear", align_corners=False,
                )[0, 0]
        # PMF-STINR Eq. (12): rescale the high-grid diagonal norm by voxel ratio.
        motion_scale = prod(low_shape) / prod(model.shape_zyx) if stage.high and rescale_mbc else 1.0
        totals = {}
        # With one sample and 1x1 feature maps, batch statistics are undefined.
        # Preserve learned/default running statistics for this small-data edge case.
        if stage.score_lr and min(len(case.angles_rad), config.batch_size) == 1:
            for module in score_model.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.eval()
        for _ in range(epochs):
            optimizer.zero_grad(set_to_none=True)
            if stage.mode == "image":
                terms = _image_terms(model, config, rng, grid, target)
            else:
                terms = projection_terms(case, model, config, stage, grid, rng, motion_scale, teacher)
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
