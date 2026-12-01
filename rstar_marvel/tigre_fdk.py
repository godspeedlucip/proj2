from __future__ import annotations

import copy
from dataclasses import dataclass
import math

import numpy as np

from rstar4d.simulation.reference import ProjectionTool

from .bridge import Grid


@dataclass(frozen=True)
class WeightedScan:
    projections: np.ndarray
    angles_rad: np.ndarray


class TigreFDK:
    """Fixed-weight circular cone-beam FDK backed by TIGRE filtering and Atb."""

    name = "tigre_centered_cone"

    def __init__(self, geometry, *, padding=(0, 0), fov_radius_yx_mm=None,
                 full_quadrature=False, filter_name="ram_lak", filter_batch=32):
        if getattr(geometry, "mode", None) != "cone" or np.any(geometry.offDetector) or np.any(
            getattr(geometry, "rotDetector", 0)
        ) or np.any(getattr(geometry, "COR", 0)):
            raise ValueError("This FDK implementation requires centered circular cone geometry")
        if len(padding) != 2 or any(not 0 <= p <= n for p, n in zip(padding, geometry.nDetector)):
            raise ValueError("Invalid VU detector padding")
        if filter_batch < 1:
            raise ValueError("Filter batch must be positive")
        self.geometry = copy.deepcopy(geometry)
        self.detector = tuple(geometry.nDetector)
        self.physical_half_fan = math.atan(geometry.sDetector[1] / (2 * float(geometry.DSD)))
        self.padding = tuple(padding)
        self.full_quadrature = full_quadrature
        self.filter_name = filter_name
        self.filter_batch = filter_batch
        self.geometry.nDetector = np.asarray(self.detector, dtype=np.int32) + 2 * np.asarray(padding, dtype=np.int32)
        self.geometry.sDetector = self.geometry.nDetector * self.geometry.dDetector
        self.mask = None
        if fov_radius_yx_mm is not None:
            if len(fov_radius_yx_mm) != 2 or min(fov_radius_yx_mm) <= 0:
                raise ValueError("Field-of-view radii require positive YX millimeters")
            # Patch geometries retain the scanner's physical FOV center, not the patch center.
            y, x = [(np.arange(n) - (n - 1) / 2) * d + center for n, d, center in
                    zip(self.geometry.nVoxel[1:], self.geometry.dVoxel[1:], self.geometry.offOrigin[1:])]
            ry, rx = fov_radius_yx_mm
            self.mask = (y[:, None] / ry) ** 2 + (x[None, :] / rx) ** 2 <= 1

    def _weights(self, angles, short):
        steps = np.abs(np.diff(angles))
        lengths = np.r_[steps[0] / 2, (steps[1:] + steps[:-1]) / 2, steps[-1] / 2]
        if not short:
            return lengths * len(angles) / lengths.sum() if self.full_quadrature else np.ones(len(angles))
        arc = lengths.sum()
        delta = (arc - math.pi) / 2
        if delta + 1e-7 < self.physical_half_fan or arc >= 2 * math.pi:
            raise ValueError("Parker weighting needs 180 degrees plus the measured detector fan")
        columns = (np.arange(self.geometry.nDetector[1]) - (self.geometry.nDetector[1] - 1) / 2)
        angle_sign = np.sign(angles[-1] - angles[0])
        fan = -angle_sign * np.arctan(columns * self.geometry.dDetector[1] / self.geometry.DSD)
        fan = np.clip(fan, -self.physical_half_fan, self.physical_half_fan)
        beta = np.abs(angles - angles[0])[:, None]
        ramp_up = 2 * (delta - fan)
        ramp_down = 2 * (delta + fan)
        left = np.sin(np.pi / 2 * np.clip(beta / np.maximum(ramp_up, 1e-12), 0, 1)) ** 2
        right = np.sin(np.pi / 2 * np.clip((arc - beta) / np.maximum(ramp_down, 1e-12), 0, 1)) ** 2
        return np.minimum(left, right) * (lengths * len(angles) / math.pi)[:, None]

    def _pad_weight(self, projections, weights):
        padded = ProjectionTool.pad_linatech(projections, self.padding[0])
        padded = ProjectionTool.pad_linatech(padded.transpose(0, 2, 1), self.padding[1]).transpose(0, 2, 1)
        weights = weights[:, None, None] if weights.ndim == 1 else weights[:, None, :]
        return np.multiply(padded, weights, dtype=np.float32)

    def _validate(self, projections, angles):
        if projections.shape != (len(angles), *self.detector) or len(angles) < 2:
            raise ValueError("Projection stack does not match circular detector geometry")

    def preprocess(self, projections, angles, *, short):
        from tigre.utilities.filtering import filtering

        self._validate(projections, angles)
        weights = self._weights(np.asarray(angles, dtype=float), short)
        angle32 = np.asarray(angles, dtype=np.float32)
        detector_coords = [(np.arange(n) - (n - 1) / 2) * d for n, d in
                           zip(self.geometry.nDetector, self.geometry.dDetector)]
        v, u = detector_coords
        dsd = float(self.geometry.DSD)
        cone = dsd / np.sqrt(dsd ** 2 + v[:, None] ** 2 + u[None, :] ** 2)
        filtered = np.empty((len(angles), *self.geometry.nDetector), dtype=np.float32)
        for start in range(0, len(angles), self.filter_batch):
            block = slice(start, min(start + self.filter_batch, len(angles)))
            block_angles = angle32[block]
            geo = copy.deepcopy(self.geometry)
            geo.check_geo(block_angles)
            geo.filter = self.filter_name
            prepared = self._pad_weight(projections[block], weights[block])
            np.multiply(prepared, cone, out=prepared)
            transformed = filtering(prepared, geo, block_angles, parker=False)
            # TIGRE filtering scales by 1/N. Keep the original scan's N for every block.
            filtered[block] = transformed * (len(block_angles) / len(angles))
        return WeightedScan(filtered, angle32)

    def _mask(self, result):
        return result if self.mask is None else np.where(self.mask[None], result, 0)

    def backproject(self, weighted, indices):
        from tigre.utilities.Atb import Atb

        indices = np.asarray(indices, dtype=int)
        if len(indices) == 0:
            return np.zeros(tuple(self.geometry.nVoxel), dtype=np.float32)
        result = Atb(weighted.projections[indices], copy.deepcopy(self.geometry),
                     weighted.angles_rad[indices], "FDK")
        return self._mask(result)

    def direct(self, projections, angles, *, short):
        from tigre.algorithms import fdk

        self._validate(projections, angles)
        weighted = self._pad_weight(projections, self._weights(np.asarray(angles, dtype=float), short))
        values = fdk(weighted, copy.deepcopy(self.geometry), np.asarray(angles, dtype=np.float32),
                     filter=self.filter_name, parker=False, dowang=False)
        return self._mask(values)

    @classmethod
    def from_manifest(cls, spec):
        """Construct the fixed FDK reconstruction grid and detector declared by the case."""
        from rstar4d.simulation.reference import TigreTool

        grid = Grid(**spec["grid"])
        affine = np.asarray(grid.affine)
        steps = np.diag(affine[:3, :3])
        if np.any(steps <= 0) or not np.allclose(affine[:3, :3], np.diag(steps)):
            raise ValueError("TIGRE requires an axis-aligned positive ZYX reconstruction grid")
        geo = TigreTool.build_tigre_geometry(grid.shape, steps, n_detector=spec["detector_shape_vu"],
                                            d_detector=spec["detector_spacing_vu_mm"],
                                            dso=spec["dso_mm"], dsd=spec["dsd_mm"])
        geo.offOrigin = (affine[:3, 3] + (np.asarray(grid.shape) - 1) * steps / 2).astype(np.float32)
        geo.offDetector = np.asarray(spec.get("off_detector_vu_mm", (0., 0.)), dtype=np.float32)
        geo.rotDetector = np.asarray(spec.get("rot_detector_rad", (0., 0., 0.)), dtype=np.float32)
        geo.COR = float(spec.get("cor_mm", 0.))
        return cls(geo, padding=spec.get("padding_vu", (0, 0)),
                   fov_radius_yx_mm=spec.get("fov_radius_yx_mm"),
                   full_quadrature=spec.get("full_quadrature", False)), grid
