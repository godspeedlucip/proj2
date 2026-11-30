from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import numpy as np

from .windows import WINDOW_COUNT


@dataclass(frozen=True)
class Calibration:
    """Polynomial in descending powers in the raw reconstruction domain."""

    coefficients: tuple[float, ...] = (1., 0.)
    preserve_zero: bool = False

    def __post_init__(self):
        if not self.coefficients or not all(math.isfinite(c) for c in self.coefficients):
            raise ValueError("Calibration coefficients must be finite and nonempty")

    def __call__(self, raw):
        if tuple(self.coefficients) == (1., 0.):
            return raw
        result = raw * 0 + self.coefficients[0]
        for coefficient in self.coefficients[1:]:
            result = result * raw + coefficient
        if self.preserve_zero:
            if isinstance(raw, np.ndarray):
                return np.where(raw == 0, 0, result)
            import torch
            return torch.where(raw == 0, 0, result)
        return result


@dataclass(frozen=True)
class SumError:
    relative_l2: float
    max_absolute: float
    dtype: str


def sum_error(reference, reconstructed):
    reference = np.asarray(reference)
    error = np.asarray(reconstructed, dtype=np.float64) - reference
    norm = np.linalg.norm(reference.astype(np.float64).ravel())
    return SumError(float(np.linalg.norm(error.ravel()) / max(norm, np.finfo(float).tiny)),
                    float(np.max(np.abs(error))), str(reference.dtype))


@dataclass
class TargetContributions:
    window: object
    short_fdk: np.ndarray
    short_contributions: np.ndarray
    full_contributions: np.ndarray
    metadata: dict
    short_error: SumError | None = None
    full_error: SumError | None = None
    short_error_map: np.ndarray | None = None
    full_error_map: np.ndarray | None = None


class ContributionPreparer:
    """Reuse fixed scan preprocessing. Backend methods operate on complete scan protocols."""

    def __init__(self, projections, views, grid, backend, intensity_domain):
        if projections.ndim != 3 or len(projections) != len(views) or not intensity_domain:
            raise ValueError("Require [N,V,U] projections, matching views and a raw intensity domain")
        if not np.isfinite(projections).all():
            raise ValueError("Projections contain nonfinite values")
        self.projections, self.views, self.grid = projections, views, grid
        self.backend, self.intensity_domain = backend, intensity_domain
        self.indices = np.arange(len(views))
        self.full_weighted = backend.preprocess(projections, views.angles_rad, short=False)
        self.full_fdk = self._backproject(self.full_weighted, self.indices)
        self._direct_full = None

    def _backproject(self, weighted, indices):
        result = self.backend.backproject(weighted, np.asarray(indices, dtype=int))
        if result.shape != self.grid.shape or not np.isfinite(result).all():
            raise ValueError("Backprojection must match the declared grid and be finite")
        return result

    def full_view(self, index):
        return self._backproject(self.full_weighted, [index])

    def prepare_target(self, window, *, audit=False):
        indices = np.asarray(window.indices, dtype=int)
        if window.status != "ok" or len(window.groups) != WINDOW_COUNT or (
            tuple(i for group in window.groups for i in group) != window.indices
            or len(indices) == 0 or indices[0] < 0 or indices[-1] >= len(self.views)
            or not np.all(np.diff(indices) == 1) or not all(window.groups)
            or tuple(self.views.ids[i] for i in indices) != window.source_view_ids
        ):
            raise ValueError(f"Phase {window.phase} lacks a complete, aligned short scan")
        angles, projections = self.views.angles_rad[indices], self.projections[indices]
        short_weighted = self.backend.preprocess(projections, angles, short=True)
        short_fdk = self._backproject(short_weighted, np.arange(len(indices)))
        short = np.stack([self._backproject(short_weighted, np.asarray(group) - indices[0])
                          for group in window.groups])
        full = np.stack([self._backproject(self.full_weighted, group) for group in window.groups])
        metadata = {"intensity_domain": self.intensity_domain, "backend": self.backend.name,
                    "short_weight_source": "fixed_short_scan", "full_weight_source": "fixed_full_scan",
                    "grid": asdict(self.grid), "window": asdict(window)}
        result = TargetContributions(window, short_fdk, short, full, metadata)
        if audit:
            if self._direct_full is None:
                self._direct_full = self.backend.direct(self.projections, self.views.angles_rad, short=False)
            direct_short = self.backend.direct(projections, angles, short=True)
            outside = np.setdiff1d(self.indices, indices, assume_unique=True)
            remaining = self._backproject(self.full_weighted, outside) if outside.size else 0
            short_sum = short.sum(axis=0)
            full_sum = full.sum(axis=0) + remaining
            result.short_error = sum_error(direct_short, short_sum)
            result.full_error = sum_error(self._direct_full, full_sum)
            result.short_error_map = short_sum - direct_short
            result.full_error_map = full_sum - self._direct_full
        return result
