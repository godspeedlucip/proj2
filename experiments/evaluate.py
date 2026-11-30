from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.ndimage import map_coordinates


@dataclass(frozen=True)
class ProfileSpec:
    half_width_mm: float
    samples: int

    def __post_init__(self):
        if self.half_width_mm <= 0 or self.samples < 7 or self.samples % 2 != 1:
            raise ValueError("Profiles require a positive width and an odd sample count of at least seven")


def wall_profiles(volume, grid, points_mm, outward_normals, protocol):
    points = np.asarray(points_mm, dtype=float)
    normals = np.asarray(outward_normals, dtype=float)
    if points.ndim != 2 or points.shape != normals.shape or points.shape[1] != 3 or not len(points):
        raise ValueError("Wall points and outward normals must have matching [N,3] shape")
    norm = np.linalg.norm(normals, axis=1)
    if not np.isfinite(points).all() or not np.isfinite(norm).all() or np.any(norm <= 0):
        raise ValueError("Physical wall points and normals must be finite and nonzero")
    distances = np.linspace(-protocol.half_width_mm, protocol.half_width_mm, protocol.samples)
    locations = points[:, None] + distances[None, :, None] * (normals / norm[:, None])[:, None]
    affine = np.asarray(grid.affine)
    coordinates = (locations - affine[:3, 3]) @ np.linalg.inv(affine[:3, :3]).T
    values = map_coordinates(np.asarray(volume), coordinates.reshape(-1, 3).T,
                             order=1, mode="constant", cval=np.nan, prefilter=False)
    return distances, values.reshape(coordinates.shape[:2])


def _edge(distances, values):
    if not np.isfinite(values).all():
        return np.nan, np.nan
    count = max(1, len(values) // 7)
    high, low = values[:count].mean(), values[-count:].mean()
    if high <= low:
        return np.nan, np.nan
    contrast = (values - low) / (high - low)
    crossings = np.flatnonzero((contrast[:-1] >= .5) & (contrast[1:] < .5))
    if not len(crossings):
        return np.nan, np.nan
    i = min(crossings, key=lambda k: abs((distances[k] + distances[k + 1]) / 2))

    def at(level, search):
        for j in search:
            if contrast[j] >= level > contrast[j + 1]:
                fraction = (contrast[j] - level) / (contrast[j] - contrast[j + 1])
                return distances[j] + fraction * (distances[j + 1] - distances[j])
        return np.nan

    edge = at(.5, [i])
    width = at(.1, range(i, len(contrast) - 1)) - at(.9, range(i, -1, -1))
    return edge, width


def phase_metrics(prediction, target, roi, grid, wall_points, normals, protocol):
    if prediction.shape != target.shape or prediction.shape != roi.shape or prediction.shape != grid.shape:
        raise ValueError("Prediction, target and ROI must match the physical grid")
    roi = np.asarray(roi, dtype=bool)
    if not roi.any():
        raise ValueError("The phase ROI is empty")
    distances, samples = wall_profiles(prediction, grid, wall_points, normals, protocol)
    _, reference = wall_profiles(target, grid, wall_points, normals, protocol)
    estimates = np.array([_edge(distances, row) for row in samples])
    baseline = np.array([_edge(distances, row) for row in reference])
    valid = np.isfinite(estimates[:, 0]) & np.isfinite(baseline[:, 0])
    error = np.abs(estimates[:, 0] - baseline[:, 0])
    widths = estimates[valid, 1]
    widths = widths[np.isfinite(widths)]
    result = {"wall_mae_mm": float(error[valid].mean()) if valid.any() else None,
              "roi_mae": float(np.abs(prediction[roi] - target[roi]).mean()),
              "measurable_profiles": int(valid.sum()), "profiles": len(valid),
              "edge_width_mm": float(widths.mean()) if len(widths) else None,
              "profile_protocol": asdict(protocol)}
    return result, (distances, samples, reference, valid)


def paired_animals(rows, conditions, *, value="wall_mae_mm", seed=17, draws=2000):
    """Pair identical animal/scan/phase/group records, then average scans and animals."""
    from collections import defaultdict

    first, second = conditions
    keyed = {}
    for row in rows:
        condition = row["condition"]
        if condition not in conditions:
            continue
        key = (row["animal_id"], row["scan_id"], row["phase"], row["group"], condition)
        if key in keyed:
            raise ValueError("Duplicate scan/phase/condition observation")
        keyed[key] = row[value]
    scans = defaultdict(list)
    missing = 0
    for key in {key[:-1] for key in keyed}:
        a, b = (keyed.get((*key, c)) for c in (first, second))
        if a is None or b is None:
            missing += 1
        else:
            scans[key[:2]].append(a - b)
    animals = defaultdict(list)
    for (animal, _scan), values in scans.items():
        animals[animal].append(float(np.mean(values)))
    by_animal = {animal: float(np.mean(values)) for animal, values in sorted(animals.items())}
    effects = np.array(list(by_animal.values()))
    interval = None
    if len(effects) >= 2:
        indices = np.random.default_rng(seed).integers(0, len(effects), size=(draws, len(effects)))
        interval = np.quantile(effects[indices].mean(axis=1), [.025, .975]).tolist()
    return {"conditions": [first, second], "animal_differences": by_animal,
            "n_animals": len(effects), "n_improved": int((effects > 0).sum()), "missing_pairs": missing,
            "mean_difference": float(effects.mean()) if len(effects) else None, "bootstrap_95": interval}
