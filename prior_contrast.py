"""LV_WIDE_1 prior on the measured native geometry, followed by NC_PG_1 readout."""
from __future__ import annotations

import csv
from dataclasses import replace
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np

import prior_noise as pg
from contrast_residual import DEFAULTS, LEVELS, _validated, structured_projection
from prior_contrast_views import ContrastViews, project_native

MODEL = "LV_WIDE_1"
COMPONENTS = ("prior_noise_streak", "prior_noise_grain")
_CURVES = tuple(f"delta_mu_{p}" for p in LEVELS if p != 160)
_VIEW_FIELDS = ("view0", "time_s", "fit_transmission", "reference_q75_net_adu", *_CURVES)


def _digest(path):
    result = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**22), b""):
            result.update(block)
    return result.hexdigest()


@lru_cache(maxsize=1)
def _bank(path, size, mtime_ns, expected):
    """Only the measured references are shared. Never reuse a simulated subject's projections."""
    if _digest(path) != expected:
        raise ValueError(f"Contrast calibration hash differs from its config: {path}")
    with np.load(path, allow_pickle=False) as z:
        data = {k: z[k] for k in ("paired", "donor", "centers", "quantiles", "real_z0", "q")}
    for name in ("paired", "donor"):
        if data[name].shape != (9, 600, 113, 113) or data[name].dtype != np.float16:
            raise ValueError(f"Invalid {name} contrast calibration in {path}")
    if (not all(np.isfinite(x).all() for x in data.values())
            or not np.array_equal(data["centers"][:, 0] + 1, LEVELS[LEVELS != 160])):
        raise ValueError(f"Invalid measured LV calibration in {path}")
    return data


def _read_bank(spec):
    path = Path(spec["bank"])
    stat = path.stat()
    return _bank(path, stat.st_size, stat.st_mtime_ns, spec["bank_sha256"])


@lru_cache(maxsize=2)
def _view_table(path, sha):
    values = np.genfromtxt(path, delimiter=",", names=True, encoding="utf-8-sig")
    if (values.shape != (600,) or values.dtype.names != _VIEW_FIELDS
            or not np.isfinite(values.view(np.float64)).all()
            or not np.array_equal(values["view0"], np.arange(600))
            or np.any(np.diff(values["time_s"]) <= 0)
            or not np.isin(values["fit_transmission"], [0, 1]).all()
            or not values["fit_transmission"].any()
            or np.any(values["reference_q75_net_adu"] <= 0)):
        raise ValueError(f"Invalid LV time or transmission calibration: {path}")
    return values


def _fingerprints(paths):
    return {p.name: [p.stat().st_size, p.stat().st_mtime_ns] for p in sorted(paths)}


def configure(noise, calibration_path, series, directory):
    """Read the per-series controls and validate the shared measured inputs before projection."""
    if noise.profile != "native":
        raise ValueError("LV_WIDE_1 requires the native prior geometry")
    with calibration_path.open("r", encoding="utf-8-sig", newline="") as f:
        row, = [r for r in csv.DictReader(f) if r["series"].strip() == series]
    fields = {k.removeprefix("prior_contrast_"): v.strip() for k, v in row.items()
              if k.startswith("prior_contrast_")}
    if fields.get("model") != MODEL or fields.get("mode") not in ("lv", "grain_only"):
        raise ValueError(f"Check prior_contrast_model and prior_contrast_mode for {series}")
    path = (calibration_path.parent / fields["config"]).resolve(strict=True)
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    if config["model"] != MODEL:
        raise ValueError(f"Expected {MODEL} in {path}")
    controls = dict(time_scale=float(fields["time_scale"]), water_mu=float(fields["water_mu"]),
                    lv_label=int(fields["lv_label"]), lv_edge_mm=float(fields["lv_edge_mm"]))
    if (not np.isfinite(list(controls.values())).all() or controls["time_scale"] < 0
            or min(controls["water_mu"], controls["lv_label"], controls["lv_edge_mm"]) <= 0):
        raise ValueError(f"Invalid LV time, attenuation, label or edge setting for {series}")
    params = dict(config["parameters"])
    for k, v in DEFAULTS.items():
        if not isinstance(v, list):
            params[k] = float(fields[k])
    if set(params) != set(DEFAULTS):
        raise ValueError(f"Missing or unknown LV transfer parameters in {path}")
    params = _validated(params)
    masks = _fingerprints(directory.glob("IM?????_mask.nii.gz"))
    if fields["mode"] == "lv" and len(masks) < 2:
        raise ValueError(f"{series}: LV mode requires two mask phases. Check prior_contrast_mode.")
    view_path = (path.parent / config["views_csv"]).resolve(strict=True)
    bank = (path.parent / config["bank"]).resolve()
    roi = np.asarray(config["transmission_roi_yx"])
    if (roi.shape != (2, 3) or roi.dtype.kind not in "iu" or np.any(roi[:, 0] < 0)
            or np.any(roi[:, 0] >= roi[:, 1]) or np.any(roi[:, 1] > [474, 648])
            or np.any(roi[:, 2] < 1)):
        raise ValueError(f"Invalid transmission ROI in {path}")
    spec = dict(model=MODEL, mode=fields["mode"], controls=controls, parameters=params,
                config=str(path), config_sha256=_digest(path), bank=str(bank),
                bank_sha256=config["bank_sha256"], views_csv=str(view_path),
                views_sha256=_digest(view_path), transmission_roi_yx=roi.tolist(),
                source_ct=_fingerprints(directory.glob("IM?????_ct.nii.gz")),
                image_gain="projection_only", transmission="auto_from_final_lines")
    _view_table(spec["views_csv"], spec["views_sha256"])
    if fields["mode"] == "lv":
        _read_bank(spec)
    return replace(noise, image_gain="projection_only",
                   signature=dict(noise.signature, contrast=spec, masks=masks))


def transmission(lines, cfg, table, roi):
    """Single net ADU scale per scan, refit on the actual structured line integrals."""
    y, x = (slice(*entry) for entry in roi)
    signal = cfg.views["incident_net_adu"].astype(np.float32)[:, None, None] * np.exp(-lines[:, y, x])
    q75 = np.quantile(signal, .75, axis=(1, 2))
    fit = table["fit_transmission"].astype(bool)
    if not np.isfinite(q75).all() or np.any(q75[fit] <= 0):
        raise ValueError("Cannot match transmission to the LV calibration")
    return float(np.exp(np.mean(np.log(table["reference_q75_net_adu"][fit] / q75[fit]))))


def _project(scan, directory, paths, groups, table, spec):
    """Each full CT is read once. Only small LV subvolumes require additional projections."""
    lv = spec["mode"] == "lv"
    if lv:
        ref = _read_bank(spec)
        targets = dict(ref, shift=np.column_stack([table[k] for k in _CURVES]))
        views = ContrastViews(scan, directory, groups, targets, spec["controls"])
    else:
        print("  Configured grain_only: no LV contrast simulation", flush=True)
        dynamic = np.empty((len(scan.angles), *scan.settings.n_detector), dtype=np.float32)
    for phase, path in paths.items():
        ids = groups[phase]
        hu, lines = project_native(scan, path, ids)
        if lv:
            views.add(phase, hu, lines)
        else:
            dynamic[ids] = lines
        del hu, lines
        print(f"  phase {phase:02d}: projected {len(ids)} views ({spec['mode']})", flush=True)
    if not lv:
        return dynamic, dynamic, dict(applied=False, reason="configured_grain_only")
    dynamic, neutral, legacy, tracks, direction, stats = views.finish()
    del views
    lines, transfer = structured_projection(
        dynamic, neutral, tracks, scan.angles, direction, ref["paired"], ref["donor"],
        spec["parameters"], legacy_dynamic=legacy)
    return dynamic, lines, dict(transfer, lv=stats)


def reconstruct(scan, directory, paths, groups, polynomial, cfg):
    spec = cfg.signature["contrast"]
    table = _view_table(spec["views_csv"], spec["views_sha256"])
    import cv2

    threads = cv2.getNumThreads()
    try:
        cv2.setNumThreads(1)
        dynamic, lines, info = _project(scan, directory, paths, groups, table, spec)
    finally:
        cv2.setNumThreads(threads)
    if not np.isfinite(lines).all() or lines.min() < 0:
        raise ValueError("Nonfinite or negative structured projections")
    factor = transmission(lines, cfg, table, spec["transmission_roi_yx"])
    cfg = replace(cfg, factor=factor)
    clean = np.polyval(polynomial, pg._ram_lak(dynamic, scan, noise=False)).astype(np.float32)
    streak = (pg._ram_lak(lines - dynamic, scan, noise=False)
              if info["applied"] else np.zeros_like(clean))
    del dynamic
    # Re-sample the calibrated readout only once, after applying the structural error.
    grain = np.float32(cfg.fdk_gain) * pg._ram_lak(pg.noise_stack(lines, cfg), scan, noise=True)
    result = clean + streak + grain
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite contrast Prior")
    metadata = dict(profile="contrast", model=MODEL, detector_model=cfg.signature["model"],
                    mode=spec["mode"], structure=info, factor=factor,
                    seed_a=cfg.seed_a, seed_b=cfg.seed_b, fdk_gain=cfg.fdk_gain,
                    image_gain=1., image_gain_source="projection_only", combined_gain=cfg.fdk_gain,
                    grain_sd=float(grain.std()), streak_sd=float(streak.std()))
    return {"prior_image_clean": clean, "prior_noise_streak": streak,
            "prior_noise_grain": grain, "prior_image": result}, metadata
