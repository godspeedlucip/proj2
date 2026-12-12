"""Per-series LV motion, relative enhancement and detector coordinates for the contrast Prior."""
from __future__ import annotations

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import ndimage as nd

from contrast_residual import LEVELS
import heart_grid as heart
import prior_noise as pg
from external_metal_crop import apply_external_metal_crop
from utils.tool import TigreTool

# IM00001..10 are sampled at ten equal fractions of the beat. Phase 11 is a
# late diastolic sample between phase 10 and phase 1.
_PHASE_TIMES = np.r_[np.arange(10) / 10, .95]


def _distances(directory, reference, pitch, label):
    """Keep only a padded native LV bounding box in memory between phases."""
    boxes = {}
    for path in sorted(Path(directory).glob("IM?????_mask.nii.gz")):
        phase = int(path.name[2:7])
        if not 1 <= phase <= len(_PHASE_TIMES):
            raise ValueError(f"Unexpected cardiac phase in {path}")
        mask = heart.source_image(path, reference)
        lv = np.asanyarray(mask.dataobj) == label
        if not lv.any():
            raise ValueError(f"Expected LV label {label} in {path}")
        region = nd.find_objects(lv, max_label=1)[0]
        lo = np.array([s.start for s in region])
        hi = np.array([s.stop for s in region])
        boxes[phase] = (lo, hi, lv[region].copy())
        del lv
    if len(boxes) < 2:
        raise ValueError(f"At least two LV mask phases are required in {directory}")
    pad = np.ceil(2.5 / pitch).astype(int)
    lo = np.maximum(np.min([b[0] for b in boxes.values()], axis=0) - pad, 0)
    hi = np.minimum(np.max([b[1] for b in boxes.values()], axis=0) + pad, reference.shape)
    distances = {}
    for phase, (start, stop, support) in boxes.items():
        region = tuple(slice(a, b) for a, b in zip(start - lo, stop - lo))
        mask = np.zeros(tuple(hi - lo), dtype=bool)
        mask[region] = support
        distances[phase] = (nd.distance_transform_edt(mask, sampling=pitch)
                            - nd.distance_transform_edt(~mask, sampling=pitch)).astype(np.float32)
    return lo, hi, distances


def _soft_mask(phase, distances, edge_mm):
    """Interpolate signed distances across the periodic phase boundary."""
    if phase in distances:
        field = distances[phase]
    else:
        phases = np.array(sorted(distances))
        times = _PHASE_TIMES[phases - 1]
        periodic = np.r_[times[-1] - 1, times, times[0] + 1]
        labels = np.r_[phases[-1], phases, phases[0]]
        time = _PHASE_TIMES[phase - 1]
        k = np.searchsorted(periodic, time)
        weight = (time - periodic[k - 1]) / (periodic[k] - periodic[k - 1])
        field = (1 - weight) * distances[labels[k - 1]] + weight * distances[labels[k]]
    return np.clip(.5 + field / edge_mm, 0, 1).astype(np.float32)


def _anchors(distances, phases, edge_mm, pages):
    core = np.min([(_soft_mask(p, distances, edge_mm) >= .999).sum((1, 2))
                   for p in phases], axis=0)
    valid = np.flatnonzero(core >= 20)
    if len(valid) < len(pages):
        raise ValueError("Too few common LV core slices for the enhancement curves")
    fractions = (pages - pages[0]) / (pages[-1] - pages[0])
    target = valid[0] + fractions * (valid[-1] - valid[0])
    anchors = np.array([valid[np.argmin(abs(valid - z))] for z in target])
    if not np.all(np.diff(anchors) > 0):
        raise ValueError("LV reference levels must map to distinct, increasing native slices")
    return anchors


def double_xy(mu):
    """Match the OpenCV bilinear sampling used for native contrast calibration."""
    import cv2

    z, h, w = mu.shape
    result = np.empty((z, h * 2, w * 2), np.float32)
    def resize(i):
        cv2.resize(mu[i], (2*w, 2*h), dst=result[i], interpolation=cv2.INTER_LINEAR)
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(resize, range(z)))
    return result


def _ax(scan, data, pitch, origin, ids):
    settings = scan.settings
    geometry = pg._native_geometry(scan.cfg, settings, ids, data.shape, pitch,
                                   settings.n_detector, origin)
    return TigreTool.project_tigre(np.ascontiguousarray(data, dtype=np.float32), geometry,
                                   scan.angles[ids], projection_type="interpolated")


def project_native(scan, path, ids):
    image = heart.source_image(path, scan.reference)
    hu = apply_external_metal_crop(np.asanyarray(image.dataobj), path,
                                   scan.settings.external_metal_crop_csv)
    expanded = double_xy(TigreTool.hu_to_mu(hu))
    lines = _ax(scan, expanded, scan.pitch / [1, 2, 2], scan.origin, ids)
    return hu, lines


def _project_local(scan, field, lo, ids):
    import cv2

    # Preserve one zero slice at either end so interpolation sees the LV boundary.
    active = np.flatnonzero(field.any(axis=(1, 2)))
    if not len(active):
        return np.zeros((len(ids), *scan.settings.n_detector), dtype=np.float32)
    start = max(0, active[0] - 1)
    local = field[start:active[-1] + 2]
    origin = (lo + [start, 0, 0] + (np.array(local.shape) - 1) / 2 - scan.cfg.center) * scan.pitch
    expanded = np.stack([cv2.resize(row, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR) for row in local])
    return _ax(scan, expanded, scan.pitch / [1, 2, 2], origin, ids)


def _tracks(scan, points, ids):
    """Find sub-pixel detector row and column of each moving physical landmark."""
    z, y, x = np.mgrid[-4:5, -4:5, -4:5]
    marker = np.exp(-.33 * (z*z + y*y + x*x)).astype(np.float32)
    h, w = scan.settings.n_detector
    result = []
    for point in points:
        ray = _ax(scan, marker, [.7]*3, point, ids)
        mass = ray.sum((1, 2), dtype=np.float64)
        if not np.all(mass > 0):
            raise ValueError("LV landmark falls outside the detector")
        result.append(np.column_stack(((ray.sum(2) @ np.arange(h)) / mass,
                                       (ray.sum(1) @ np.arange(w)) / mass)))
        del ray
    return np.array(result)


def _directions(scan, points, counts):
    # Reproduce the rounded output level of the reference marker at crop page 160.
    center = (np.array(heart.SHAPE) - 1) / 2
    pt = np.average(points, axis=0, weights=counts)
    pt[0] = np.rint(pt[0])
    point = (pt - center) * scan.cfg.spacing
    markers = point + np.array([[0., 0., 0.], [0., 0., 6.], [0., 6., 0.]])
    rays = _tracks(scan, markers, np.arange(len(scan.angles)))
    return np.rad2deg(np.arctan2((rays[2] - rays[0])[:, 1], (rays[1] - rays[0])[:, 1]))


def _legacy_delta(alpha, mu, quantiles, probability):
    """Reference histogram for the previous projection residual only."""
    delta = np.zeros_like(mu)
    for z in np.flatnonzero(np.any(alpha, axis=(1, 2))):
        use = alpha[z] > 0
        inner = alpha[z] >= .999
        vals = mu[z][use]
        sample = np.sort(mu[z][inner if inner.sum() >= 5 else use])
        rank = (sample.searchsorted(vals) + sample.searchsorted(vals, side="right")) / (2 * len(sample))
        target = np.interp(rank, probability, quantiles[z])
        delta[z][use] = alpha[z][use] * (target - vals)
    return delta


class ContrastViews:
    """Accumulate three forward projections with one read of each source CT.

    The absolute-target branch is needed only for the calibrated legacy detail
    term. Only the relative, phase-centered enhancement enters the anatomy FDK.
    """

    def __init__(self, scan, directory, indices_by_phase, targets, params):
        self.scan = scan
        self.groups = {p: np.asarray(ids, dtype=np.int64) for p, ids in indices_by_phase.items()}
        if (not self.groups or any(not 1 <= p <= len(_PHASE_TIMES) or not len(ids)
                                   for p, ids in self.groups.items())
                or not np.array_equal(np.sort(np.concatenate(list(self.groups.values()))),
                                      np.arange(len(scan.angles)))):
            raise ValueError("LV phase groups must cover all views exactly once")
        self.water = np.float32(params.get("water_mu", .020))
        self.edge = float(params.get("lv_edge_mm", 1.4))
        self.scale = float(params.get("time_scale", .45))
        label = int(params.get("lv_label", 2))
        if (not np.all(np.isfinite([self.water, self.edge, self.scale]))
                or self.water <= 0 or self.edge <= 0 or self.scale < 0 or label <= 0):
            raise ValueError("Invalid LV reference attenuation, mask label, width or time scale")
        self.pages = targets["centers"][:, 0].astype(int) + 1
        self.shift = targets["shift"].astype(np.float64)
        self.probability = targets["q"]
        z0, quantiles = targets["real_z0"], targets["quantiles"]
        n = len(scan.angles)
        if (not len(z0) or not len(self.probability)
                or not np.array_equal(self.pages, LEVELS[LEVELS != 160])
                or self.shift.shape != (n, len(self.pages))
                or quantiles.shape != (len(z0), len(self.probability))
                or np.any(np.diff(z0) <= 0) or z0[0] > self.pages[0]-1 or z0[-1] < self.pages[-1]-1
                or not np.all(np.diff(self.probability) > 0)
                or not np.all(np.isfinite(quantiles)) or not np.all(np.isfinite(self.shift))):
            raise ValueError("Unexpected LV time or quantile calibration")
        denominator = quantiles[np.searchsorted(z0, self.pages - 1), len(self.probability)//2] - self.water
        if np.any(denominator <= 0):
            raise ValueError("Reference LV attenuation must exceed the neutral attenuation")
        ratio = self.shift / denominator
        self.modulation = np.empty_like(ratio)
        for ids in self.groups.values():
            self.modulation[ids] = self.scale * (ratio[ids] - ratio[ids].mean(axis=0))
        if np.max(np.abs(self.modulation)) >= 1:
            raise ValueError("LV relative modulation exceeds the original enhanced component")
        self.lo, hi, self.distances = _distances(directory, scan.reference, scan.pitch, label)
        self.region = tuple(slice(a, b) for a, b in zip(self.lo, hi))
        self.anchors = _anchors(self.distances, self.groups, self.edge, self.pages)
        self.z = np.rint(np.interp(LEVELS, self.pages, self.anchors)).astype(int)
        axis = np.arange(hi[0] - self.lo[0])
        self.hats = np.array([np.interp(axis, self.anchors, v) for v in np.eye(len(self.anchors))],
                             dtype=np.float32)
        real_z = np.interp(axis, self.anchors, self.pages - 1)
        self.qtab = np.column_stack([np.interp(real_z, z0, q) for q in quantiles.T])
        shape = (n, *scan.settings.n_detector)
        self.dynamic = np.empty(shape, np.float32)
        self.neutral = np.empty_like(self.dynamic)
        self.legacy = np.empty_like(self.dynamic)
        self.tracks = np.empty((len(LEVELS), n, 2), np.float32)
        self.centers = {}
        self.original = np.empty_like(self.modulation)
        self.assigned = np.empty_like(self.modulation)

    def add(self, phase, hu, lines):
        """Project LV changes on the raw (cropped for external metal) CT of this phase."""
        ids = self.groups[phase]
        if phase in self.centers or lines.shape != (len(ids), *self.scan.settings.n_detector):
            raise ValueError(f"Duplicate or incomplete LV projections for phase {phase}")
        alpha = _soft_mask(phase, self.distances, self.edge)
        mu = TigreTool.hu_to_mu(hu[self.region])
        inc = alpha * np.maximum(mu - self.water, 0)
        for j, z in enumerate(self.anchors):
            inside = alpha[z] >= .999
            self.original[ids, j] = mu[z][inside].mean(dtype=np.float64)
            self.assigned[ids, j] = (self.original[ids, j]
                                      + self.modulation[ids, j]*inc[z][inside].mean(dtype=np.float64))
        self.neutral[ids] = lines + _project_local(self.scan, alpha*(self.water - mu), self.lo, ids)
        change = np.zeros_like(lines)
        delta = _legacy_delta(alpha, mu, self.qtab, self.probability)
        legacy = lines + _project_local(self.scan, delta, self.lo, ids)
        for j, hat in enumerate(self.hats):
            if self.scale:
                coeff = _project_local(self.scan, inc*hat[:, None, None], self.lo, ids)
                change += coeff * self.modulation[ids, j, None, None].astype(np.float32)
                del coeff
            length = _project_local(self.scan, alpha*hat[:, None, None], self.lo, ids)
            legacy += self.shift[ids, j, None, None].astype(np.float32) * length
            del length
        self.dynamic[ids] = lines + change
        self.legacy[ids] = legacy
        nz = np.array([[z, *nd.center_of_mass(alpha[z])] for z in self.z])
        mm = (self.lo + nz - self.scan.cfg.center)*self.scan.pitch
        self.tracks[:, ids] = _tracks(self.scan, mm, ids)
        marker = np.flatnonzero(LEVELS == 160)[0]
        self.centers[phase] = mm[marker]/self.scan.cfg.spacing + (np.array(heart.SHAPE)-1)/2

    def finish(self):
        if self.centers.keys() != self.groups.keys():
            raise ValueError("Missing CT phases for the LV projections")
        if not all(np.isfinite(p).all() for p in (self.dynamic, self.neutral, self.legacy, self.tracks)):
            raise ValueError("Non-finite LV projections or detector tracks")
        drift = float(abs(self.assigned.mean(0) - self.original.mean(0)).max())
        if drift > 1e-10:
            raise ValueError("Time modulation changed the mean LV attenuation")
        keys = sorted(self.groups)
        directions = _directions(self.scan, [self.centers[k] for k in keys], [len(self.groups[k]) for k in keys])
        info = dict(reference_pages=self.pages.tolist(), native_z0=(self.anchors+self.lo[0]).tolist(),
                    mask_phases=sorted(self.distances), time_scale=self.scale, max_mean_error=drift,
                    original_mean=self.original.mean(0).tolist(), assigned_mean=self.assigned.mean(0).tolist(),
                    modulation_range=[float(self.modulation.min()), float(self.modulation.max())])
        return self.dynamic, self.neutral, self.legacy, self.tracks, directions, info
