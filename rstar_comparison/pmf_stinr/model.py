"""PMF-STINR scan-time implicit representation and B-spline reconstruction."""


from dataclasses import dataclass
from typing import Optional
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


from ..shared.spline_inr import (
    HashEncoding,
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
)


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


def _projection_terms(case, model, config, stage, grid, rng, motion_scale, teacher):
    rows = _random_rows(case, rng, config.batch_size)
    measured = _views(case, rows, model.device)
    reference = model.spatial.render_grid(grid)
    terms = {}
    if stage.mode == "static":
        terms["projection"] = F.mse_loss(case.project(reference, rows, backend=config.backend), measured)
    if stage.active:
        basis = model.motion.dense(grid.shape[:-1], active=stage.active)
        time = torch.as_tensor(case.scan_time[rows], dtype=torch.float32, device=model.device)
        scores = model.temporal(time)
        if stage.mode == "dynamic":
            terms["projection"], _ = _dynamic_loss(
                case, config, reference, grid, basis, scores, rows, measured, consistency=False,
            )
        if stage.mbc:
            terms["mbc"] = _mbc_penalty(basis, motion_scale)
    if stage.tv:
        terms["tv"] = _tv(reference)
    return terms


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
    return _fit(case, model, config, _PMF_STAGES, model.temporal, _projection_terms, rescale_mbc=True)
