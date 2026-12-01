"""TIGRE operators on array-order ZYX voxel grids and VU detector grids."""
import functools

import numpy as np
from scipy.ndimage import affine_transform

from .cases import checked_ids


@functools.lru_cache()
def available_cuda():
    try:
        from tigre.utilities.gpu import getGpuNames
        return bool(getGpuNames())
    except (ImportError, RuntimeError, OSError):
        return False


def make_geometry(case, ids, grid, padding=(0, 0)):
    import tigre

    ids = checked_ids(case, ids)
    if not len(ids):
        raise ValueError(f"{case['key']}: geometry requires at least one view")
    rows = [case["rows"][i] for i in ids]
    if [r["view_id"] for r in rows] != ids.tolist():
        raise ValueError(f"{case['key']}: geometry rows are not in global ID order")
    g = tigre.geometry(mode="cone", high_resolution=True)
    g.nVoxel = np.asarray(grid["shape"], dtype=np.int32)
    g.dVoxel = np.asarray(grid["spacing_mm"], dtype=float)
    g.sVoxel = g.nVoxel * g.dVoxel
    g.offOrigin = np.asarray(grid["off_origin_mm"], dtype=np.float32)
    g.nDetector = np.asarray(case["shape"][1:], dtype=np.int32) + 2 * np.asarray(padding, np.int32)
    g.dDetector = np.asarray(case["detector_spacing"], dtype=float)
    g.sDetector = g.nDetector * g.dDetector
    g.angles = np.asarray([r["angle_rad"] for r in rows], np.float32)
    g.DSO = np.asarray([r["dso"] for r in rows], np.float32)
    g.DSD = np.asarray([r["dsd"] for r in rows], np.float32)
    g.offDetector = np.asarray([r["offset_vu"] for r in rows], np.float32)
    g.rotDetector = np.asarray([r["detector_rotation"] for r in rows], np.float32)
    g.COR = 0.
    g.accuracy = 0.5
    return g


def forward(volume, geometry):
    import tigre
    return tigre.Ax(np.ascontiguousarray(volume, dtype=np.float32), geometry, geometry.angles,
                    projection_type="Siddon")


def backproject(rays, geometry):
    import tigre
    return tigre.Atb(np.ascontiguousarray(rays, dtype=np.float32), geometry, geometry.angles,
                     backprojection_type="matched")


def index_to_world(grid, axis=None):
    shape, spacing, center = (np.asarray(grid[k], dtype=float)
                              for k in ("shape", "spacing_mm", "off_origin_mm"))
    axes = tuple(c + (np.arange(int(n)) - (n - 1) / 2) * d
                 for n, d, c in zip(shape, spacing, center))
    return axes if axis is None else axes[axis]


def export_volume(volume, fit_grid, output_grid):
    if tuple(volume.shape) != tuple(fit_grid["shape"]):
        raise ValueError("volume shape does not match the fit grid")
    for g in (fit_grid, output_grid):
        if g["axes"] != "ZYX" or not np.array_equal(g["direction"], np.eye(3)):
            raise ValueError("only identity-direction ZYX grids are supported")
    if fit_grid == output_grid:
        return np.asarray(volume, dtype=np.float32)
    fit_step = np.asarray(fit_grid["spacing_mm"], float)
    ratio = np.asarray(output_grid["spacing_mm"], float) / fit_step
    shift = (np.array([a[0] for a in index_to_world(output_grid)])
             - np.array([a[0] for a in index_to_world(fit_grid)])) / fit_step
    # Suppress tiny floating-point drift on axial borders shared by both grids.
    shift = np.where(np.abs(shift - np.rint(shift)) < 1e-10, np.rint(shift), shift)
    return affine_transform(volume, np.diag(ratio), offset=shift,
                            output_shape=tuple(output_grid["shape"]), output=np.float32,
                            order=1, mode="constant", cval=0, prefilter=False)


class TigreOperators:
    """Keep lightweight per-view geometry and batch predictor calls."""
    def __init__(self, case, grid):
        self.case, self.grid = case, grid
        self._geometry = {}

    def _get(self, ids):
        ids = tuple(ids)
        if len(ids) > 1:
            return make_geometry(self.case, ids, self.grid)
        if ids not in self._geometry:
            self._geometry[ids] = make_geometry(self.case, ids, self.grid)
        return self._geometry[ids]

    def forward(self, volume, ids):
        return forward(volume, self._get(ids))

    def backproject(self, rays, ids):
        return backproject(rays, self._get(ids))

    def fit_forward(self, volume, ids, batch=64):
        return np.concatenate([self.forward(volume, ids[i:i + batch])
                               for i in range(0, len(ids), batch)], axis=0)
