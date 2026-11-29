"""DREME dual-task reconstruction, augmentation and single-projection motion."""


from dataclasses import dataclass
from math import ceil
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


from ..shared.spline_inr import (
    SplineMotion,
    _CommonConfig,
    _DynamicVolume,
    _Stage,
    _configure,
    _dynamic_loss,
    _fit,
    _mbc_penalty,
    _random_rows,
    _tv,
    _views,
    _warp,
)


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


_DREME_STAGES = (
    _Stage("I-a", "image", 4e-4),
    _Stage("I-b", "static", 4e-5, tv=True),
    _Stage("I-c", "dynamic", 1e-5, 1e-3, 1e-3, active=3, tv=True, mbc=True),
    _Stage("II-a", "image", 1e-3, high=True),
    _Stage("II-b", "dynamic", 4e-4, high=True, active=3, tv=True, augment="angle"),
    _Stage("II-c", "dynamic", 1e-4, 1e-4, 1e-4, high=True, active=3, tv=True, mbc=True, augment="angle"),
    _Stage("II-d", "augmentation", score_lr=1e-4, high=True, active=3, augment="deform"),
)


def _augment_scores(scores, rng, deform):
    if not deform:
        return scores.detach()
    shared = rng.uniform(0.6, 2.0, size=(len(scores), 1, 1))
    per_coefficient = rng.uniform(0.8, 1.2, size=scores.shape)
    return scores.detach() * scores.new_tensor(shared * per_coefficient)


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


def _projection_terms(case, model, config, stage, grid, rng, motion_scale, teacher):
    rows = _random_rows(case, rng, config.batch_size)
    measured = _views(case, rows, model.device) if teacher is None else None
    reference = model.spatial.render_grid(grid)
    terms = {}
    if stage.mode == "static":
        terms["projection"] = F.mse_loss(case.project(reference, rows, backend=config.backend), measured)
    if stage.active:
        basis = model.motion.dense(grid.shape[:-1], active=stage.active)
        scores = model.encoder(measured) if teacher is None else teacher[rows]
        if stage.mode == "dynamic":
            consistency = stage.mbc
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
    return _fit(
        case, model, config, _DREME_STAGES, model.encoder, _projection_terms,
        extra_weights={"self_consistency": config.inverse_weight, "zero_mean": config.zero_mean_weight,
                       "augmentation": config.augmentation_weight},
        teacher_scores=_teacher_scores,
    )
