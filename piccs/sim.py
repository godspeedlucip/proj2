"""Input adapter for Round 5 measured-domain synthetic rays (no GT images)."""
from pathlib import Path

import numpy as np

from .cases import grid, read_mapping
from .io import load_json

ANIMAL = "Control_1_7569"
SERIES = "Heart_with_contrast_stomach"
ROUND = "AHFP-Round-5"


def manifest_entry(manifest, root, key):
    expected = (root / "data" / "pig" / ROUND).resolve()
    if Path(manifest["round_root"]).resolve() != expected:
        raise ValueError(f"{key}: manifest is not from this Round 5 root")
    source = expected / ANIMAL / SERIES
    matches = [r for r in manifest["series"]
               if Path(r["source_directory"]).resolve() == source and r["status"] == "complete"]
    if len(matches) != 1:
        raise ValueError(f"{key}: expected one complete record in manifest")
    return matches[0]


def read_case(root):
    here = root / "uniform_20_cycles"
    key = f"sim/{ROUND}/{ANIMAL}/{SERIES}/uniform_20_cycles"
    recon = here / "outputs" / "recon"
    gt = here / "outputs" / "gt"
    local = recon / ANIMAL / SERIES
    rm, gm = (base / "manifest.json" for base in (recon, gt))
    recon_meta, gt_meta = load_json(rm), load_json(gm)
    a, b = (manifest_entry(m, root, key) for m in (recon_meta, gt_meta))
    settings = a["settings"]
    if any(a[k] != b[k] for k in ("phase_files", "settings", "volume_shape_zyx",
                                 "original_voxel_spacing_mm_zyx")):
        raise ValueError(f"{key}: reconstruction and reference provenance differ")
    if recon_meta["attenuation_calibration"] != gt_meta["attenuation_calibration"]:
        raise ValueError(f"{key}: attenuation calibrations differ")
    config = local / "reconstruction_config.json"
    if load_json(config)["settings"] != settings:
        raise ValueError(f"{key}: reconstruction config differs from manifest")
    path = local / "projections.npy"
    raw = np.load(path, mmap_mode="r", allow_pickle=False)
    shape = raw.shape
    if shape != (600, 474, 648) or raw.dtype != np.float32 or shape != tuple(
            settings[k] for k in ("n_projections", "n_detector_rows", "n_detector_cols")):
        raise ValueError(f"{key}: unexpected projection header {shape}/{raw.dtype}")
    phases = list(range(settings["min_phase"], settings["max_phase"] + 1))
    mapping = here / "settings" / "projection_phase_mapping.csv"
    rows = read_mapping(mapping, shape[0], phases, key)
    # Match the generator: float64 degree linspace and deg2rad, then cast.
    angles = np.deg2rad(np.linspace(0, settings["angle_span_deg"], shape[0],
                                    endpoint=False)).astype(np.float32)
    for i, rec in enumerate(rows):
        if abs(rec["angle_deg"] - i * settings["angle_span_deg"] / shape[0]) > 1e-6:
            raise ValueError(f"{key}: bad angle at view {i}")
        rec.update(angle_rad=float(angles[i]), dso=settings["dso_mm"], dsd=settings["dsd_mm"],
                   offset_vu=[0., 0.], detector_rotation=[0., 0., 0.],
                   phase_source="round5_uniform_cycle_projection_generator")
    counts = {str(p): sum(r["phase"] == p for r in rows) for p in phases}
    if counts != a["phase_view_counts"]:
        raise ValueError(f"{key}: mapping and reconstruction phase counts differ")
    return dict(kind="sim-round5", key=key, shape=list(shape), domain="line_integral",
                detector_spacing=[settings["d_detector_row_mm"], settings["d_detector_col_mm"]],
                phases=phases, rows=rows, mapping_is_simulation_assumption=False,
                measurement=str(path),
                fit_grid=grid(a["volume_shape_zyx"], a["used_voxel_spacing_mm_zyx"],
                              a["projection_off_origin_mm_zyx"]),
                output_grid=grid(a["prior_shape_zyx"], a["reconstruction_voxel_spacing_mm_zyx"], [0., 0., 0.]),
                fdk=dict(filter="ram_lak", dowang=True,
                         padding=[settings["padding_row_pixels"], settings["padding_col_pixels"]],
                         mask_shrink=settings["fov_mask_shrink_pixels"]),
                baseline=dict(prior=str(local / "prior_image.tif"),
                              phase1=str(local / "phase_01_reconstruction.tif")),
                provenance_paths=[rm, gm, config, mapping,
                                  here / "settings" / "cycle.csv", here / "settings" / "compare.csv",
                                  root / "data" / "round5_contrast_recon_settings.csv"])
