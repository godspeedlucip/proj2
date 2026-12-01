"""Input adapter for the calibrated S1/S2 acquisition."""
from pathlib import Path

import numpy as np
import tifffile

from .cases import grid, read_mapping
from .io import load_json

RAW_FILES = dict(angles="angles_h.raw", DSO="sod_h.raw", DSD="sdd_h.raw",
                 uoffset="uoffset_h.raw", voffset="voffset_h.raw", theta="theta_h.raw")
PHASE_DIR = "phase_reconstructions_fov137p14_right20pct_cycle_assumed"


def load_geometry(directory, n_views):
    series = {name: np.fromfile(Path(directory) / file, dtype="<f4")
              for name, file in RAW_FILES.items()}
    for name, values in series.items():
        if values.shape != (n_views,) or not np.isfinite(values).all():
            raise ValueError(f"{directory}: {name} must have {n_views} finite values")
    if (series["DSO"] <= 0).any() or (series["DSD"] <= series["DSO"]).any():
        raise ValueError(f"{directory}: invalid DSO/DSD")
    series["angles"] -= series["angles"][0]
    series["uoffset"] *= 0.308
    series["voffset"] *= 0.308
    series["theta"] *= np.pi / 180
    return series


def select_geometry(series, ids):
    return {name: values[ids] for name, values in series.items()}


def assign_ecg(view_times, peaks, bins):
    view_times, peaks = np.asarray(view_times, float), np.asarray(peaks, float)
    if (bins < 1 or view_times.ndim != 1 or peaks.ndim != 1 or peaks.size < 2
            or not np.isfinite(view_times).all() or not np.isfinite(peaks).all()
            or np.any(np.diff(peaks) <= 0) or np.any(np.diff(view_times) <= 0)):
        raise ValueError("ECG requires finite ascending view times and at least two distinct R peaks")
    labels, fractions = [], []
    for t, right in zip(view_times, np.searchsorted(peaks, view_times, side="right")):
        if right == 0 or right == peaks.size:
            labels.append(None)
            fractions.append(None)
        else:
            f = float((t - peaks[right - 1]) / (peaks[right] - peaks[right - 1]))
            fractions.append(f)
            labels.append(min(int(f * bins) + 1, bins))
    return labels, fractions


def read_case(root, mapping=None, ecg=None):
    here = root / "data" / "真实数据" / "astra_to_fdk"
    saved = here / PHASE_DIR
    manifest = saved / "phase_reconstruction_manifest.json"
    measurement = here / "proj_quality_check.tif"
    with tifffile.TiffFile(measurement) as tf:
        shape, dtype = tf.series[0].shape, tf.series[0].dtype
    if shape != (600, 474, 648) or dtype != np.uint16:
        raise ValueError(f"{measurement}: unexpected header {shape}/{dtype}")
    meta = load_json(manifest)
    series = load_geometry(here, shape[0])
    phases = list(range(1, (int(ecg.get("bins", 11)) if ecg else 11) + 1))
    assumed = mapping is None and ecg is None
    key = "real/heart_fov137/" + ("cycle_assumed" if assumed else ("ecg" if ecg else "mapped"))
    if ecg:
        if len(ecg["view_times_s"]) != shape[0]:
            raise ValueError(f"{key}: a projection timestamp is required for every view")
        labels, fractions = assign_ecg(ecg["view_times_s"], ecg["r_peaks_s"], len(phases))
        records = [dict(phase=label, time_s=t, phase_fraction=f,
                        gating_window_fraction=1 / len(phases),
                        excluded_reason=None if label is not None else "not_bracketed_by_r_peaks")
                   for label, t, f in zip(labels, ecg["view_times_s"], fractions)]
    else:
        mapping = Path(mapping) if mapping else saved / "projection_phase_mapping.csv"
        records = read_mapping(mapping, shape[0], phases, key)
    rows = []
    for i, rec in enumerate(records):
        angle_deg = float(np.rad2deg(series["angles"][i]))
        if "angle_deg" in rec and abs(rec["angle_deg"] - angle_deg) > 1e-4:
            raise ValueError(f"{key}: mapping and calibration angle disagree at view {i}")
        rows.append(dict(rec, view_id=i, angle_deg=angle_deg,
                         angle_rad=float(series["angles"][i]),
                         dso=float(series["DSO"][i]), dsd=float(series["DSD"][i]),
                         offset_vu=[float(series[k][i]) for k in ("voffset", "uoffset")],
                         detector_rotation=[-float(series["theta"][i]), 0., 0.],
                         phase_source="assumed_cycle_csv" if assumed else ("ecg" if ecg else "measured_mapping")))
    if assumed:
        observed = {str(p): sum(r["phase"] == p for r in rows) for p in phases}
        if observed != meta["phase_view_counts"]:
            raise ValueError(f"{key}: phase counts disagree with S2 manifest")
    geom = meta["geometry"]
    spacing = geom["d_voxel_mm_zyx"]
    return dict(kind="real", key=key, shape=list(shape), domain="raw_uint16",
                detector_spacing=[0.616, 0.616], phases=phases, rows=rows,
                mapping_is_simulation_assumption=assumed, measurement=str(measurement),
                fit_grid=grid([256, 576, 576], spacing, [0., 0., 0.]),
                output_grid=grid(geom["n_voxel_zyx"], spacing, geom["off_origin_mm_zyx"]),
                fdk=dict(filter="hann", dowang=False, padding=[0, 0]),
                baseline=dict(prior=str(here / "recon_quality_check_heart_fov137p14_right20pct.tif"),
                              phase1=str(saved / "phase_01_reconstruction.tif")) if assumed else {},
                provenance_paths=[manifest, *(here / f for f in RAW_FILES.values()),
                                  *([mapping] if mapping is not None else [])])
