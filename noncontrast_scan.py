"""Registered AHFP noncontrast sampling and TIGRE acquisition in With coordinates."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import affine_transform, zoom

if __package__:
    from . import heart_grid as heart
    from .external_metal_crop import apply_external_metal_crop
    from .noncontrast_metal import find_external_metal
    from .utils.phase_mapping import build_projection_phase_mapping
    from .utils.tool import TigreTool
else:
    import heart_grid as heart
    from external_metal_crop import apply_external_metal_crop
    from noncontrast_metal import find_external_metal
    from utils.phase_mapping import build_projection_phase_mapping
    from utils.tool import TigreTool


@dataclass(frozen=True)
class Sampling:
    shape: tuple
    off_origin: np.ndarray
    output_ce: np.ndarray
    output_nc: np.ndarray
    iso_ce: np.ndarray
    iso_nc: np.ndarray


def affine(step, offset):
    result = np.diag([*step, 1.0])
    result[:3, 3] = offset
    return result


def sampling(pair, grid):
    """Compose the validated CE-to-NC mapping once, including rotations and unequal pitches."""
    m = np.asarray(pair["transform"], float)
    sp = np.asarray(pair["with_spacing"], float)
    shape = np.asarray(pair["with_shape"])
    rotation = np.diag(pair["without_spacing"]) @ m[:3, :3] @ np.diag(1/sp)
    if (not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
            or np.linalg.det(rotation) <= 0 or not np.array_equal(m[3], [0, 0, 0, 1])):
        raise ValueError("Invalid rigid With-to-Without transform")
    if np.any(np.asarray(grid.center) < 0) or np.any(np.asarray(grid.center) >= shape):
        raise ValueError("With isocenter outside the CT")
    output = affine(*grid.output_sampling(sp))
    plan = grid.projection_sampling(shape, sp)
    iso = affine(plan.stride, plan.offset)
    # Match the float32 header pitch used by heart_grid.HeartScan for TIGRE's origin.
    origin = grid.projection_sampling(shape, sp.astype("f4")).off_origin.astype("f4")
    return Sampling(plan.shape, origin, output, m @ output, iso, m @ iso)


def read_source(path, pair, *, mask=False):
    img = heart.source_image(path)
    expected = np.diag([*pair["without_spacing"], 1.0])
    if (img.shape != tuple(pair["without_shape"]) or not np.allclose(img.affine, expected, rtol=0, atol=1e-6)
            or img.dataobj.slope != 1 or img.dataobj.inter != 0
            or (not mask and img.get_data_dtype() != np.int16)):
        raise ValueError(f"Unexpected native NC grid or intensity encoding: {path}")
    return img


def read_hu(path, pair, crop_file):
    hu = np.asarray(read_source(path, pair).dataobj)
    if not hu.flags.writeable:
        hu = hu.copy(order="K")
    if crop_file:
        return apply_external_metal_crop(hu, path, crop_file)
    indices, _ = find_external_metal(hu, pair["without_spacing"])
    hu.flat[indices] = -1000
    return hu


def sample_roi(data, plan, *, labels=False):
    m = plan.output_nc
    return affine_transform(data, m[:3, :3], m[:3, 3], output_shape=heart.SHAPE,
                            order=0 if labels else 1, mode="grid-constant", cval=0,
                            prefilter=False, output="u1" if labels else "f4")


def validity(hu, plan, pair):
    valid = sample_roi(hu != -2048, plan) >= 1 - 1e-6
    for i, n in enumerate(pair["with_shape"]):
        coord = plan.output_ce[i, i] * np.arange(heart.SHAPE[i]) + plan.output_ce[i, 3]
        valid.swapaxes(i, 0)[(coord < 0) | (coord > n - 1)] = False
    return valid


def to_mu(hu):
    mu = np.maximum(hu.astype("f4") + 1000, 0)
    mu *= np.float32(2e-5)
    return mu


def projection_input(hu, pair, plan, workers):
    """Resample the full shared scan, then densify XY only for the projector."""
    import cv2

    m = np.asarray(pair["transform"])
    diagonal = np.allclose(m[:3, :3], np.diag(np.diag(m[:3, :3])), atol=1e-10, rtol=0)
    if diagonal:
        for i, n in enumerate(pair["with_shape"]):
            ce = (np.arange(hu.shape[i]) - m[i, 3]) / m[i, i]
            hu.swapaxes(0, i)[(ce < -.5) | (ce >= n-.5)] = -1000
    mu = to_mu(hu)
    iso = np.empty(plan.shape, "f4")
    t = plan.iso_nc

    def slab(z):
        s = slice(z, z+10)
        affine_transform(mu, t[:3, :3], t[:3, 3]+t[:3, 0]*z, output_shape=iso[s].shape,
                         output=iso[s], order=1, mode="grid-constant", cval=0, prefilter=False)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(slab, range(0, len(iso), 10)))
    del mu
    for i, n in enumerate(pair["with_shape"]):
        ce = plan.iso_ce[i, 3] + np.arange(iso.shape[i])*plan.iso_ce[i, i]
        bad = (ce < -.5) | (ce >= n-.5)
        if diagonal:
            nc = m[i, i]*ce + m[i, 3]
            bad |= (nc < -.5) | (nc >= hu.shape[i]-.5)
        iso.swapaxes(0, i)[bad] = 0
    expanded = np.empty(np.array(plan.shape)*[1, 2, 2], "f4")

    def resize(i):
        cv2.resize(iso[i], (expanded.shape[2], expanded.shape[1]), dst=expanded[i],
                   interpolation=cv2.INTER_LINEAR)

    with ThreadPoolExecutor(min(workers, 7)) as pool:
        list(pool.map(resize, range(len(iso))))
    z = len(iso)//2
    ref = zoom(iso[z:z+1], (1, 2, 2), order=1, grid_mode=True, mode="nearest", prefilter=False)
    np.testing.assert_allclose(expanded[z], ref[0], rtol=0, atol=1e-7)
    return expanded


def acquisition(row):
    keys = ("n_detector_rows", "n_detector_cols", "d_detector_row_mm", "d_detector_col_mm",
            "dso_mm", "dsd_mm", "n_projections", "angle_span_deg", "min_phase", "max_phase",
            "padding_row_pixels", "padding_col_pixels")
    s = {k: float(row[k]) if k.endswith(("_mm", "_deg")) else int(row[k]) for k in keys}
    if (s["min_phase"], s["max_phase"]) != (1, 10):
        raise ValueError("Expected phases 01-10")
    if any(not np.isfinite(v) or v <= 0 for v in s.values()):
        raise ValueError("Invalid scanner geometry")
    return s


def phase_groups(s, cycle_csv):
    rows = build_projection_phase_mapping(
        Path(cycle_csv), n_phases=len(heart.PHASES), phase_labels=heart.PHASES,
        min_phase=s["min_phase"], max_phase=s["max_phase"],
        n_projections=s["n_projections"], angle_span_deg=s["angle_span_deg"])
    if [r.projection_index for r in rows] != list(range(s["n_projections"])):
        raise ValueError("Incomplete or duplicate view assignment")
    labels = np.array([r.phase_label for r in rows])
    groups = {k: np.flatnonzero(labels == k) for k in heart.PHASES}
    if any(ix.size == 0 for ix in groups.values()) or sum(map(len, groups.values())) != len(rows):
        raise ValueError("Invalid phase groups")
    return groups


class NoncontrastScan:
    def __init__(self, s, plan):
        self.settings = s
        self.angles = TigreTool.make_angles(s["n_projections"], 0, s["angle_span_deg"])
        self.detector = (s["n_detector_rows"], s["n_detector_cols"])
        padding = np.array([s["padding_row_pixels"], s["padding_col_pixels"]])
        geom = dict(d_detector=(s["d_detector_row_mm"], s["d_detector_col_mm"]),
                    dso=s["dso_mm"], dsd=s["dsd_mm"])
        self.source = TigreTool.build_tigre_geometry(np.array(plan.shape)*[1, 2, 2],
                        heart.PROJECTION_PITCH, n_detector=self.detector, **geom)
        self.source.offOrigin = plan.off_origin
        self.roi = TigreTool.build_tigre_geometry(heart.SHAPE, (heart.PITCH,)*3,
                        n_detector=np.array(self.detector)+2*padding, **geom)

    def project(self, data, angles):
        v = TigreTool.project_tigre(data, self.source, angles, projection_type="interpolated")
        if v.shape != (len(angles), *self.detector) or not np.isfinite(v).all():
            raise ValueError("Invalid NC projections")
        return v

    def fdk(self, views, angles):
        s = self.settings
        padded = heart.pad_detector(views, s["padding_row_pixels"], s["padding_col_pixels"])
        return TigreTool.reconstruct_tigre(padded, self.roi, angles, fdk_filter="hann")
