"""Replay per-series H-iso parameters for full-view Priors. No fitting or native fallback."""
from __future__ import annotations

import csv
from dataclasses import replace
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

import heart_grid as heart
import prior_noise as pg
from prior_contrast import _digest, _fingerprints, _read_bank
from series_calibration import apply_reconstruction_calibration

MODEL = "H_ISO_1"
LIBRARY = Path(__file__).resolve().parent / "h_projector" / "projector_h.dll"


@lru_cache(maxsize=2)
def _checked(path, size, mtime_ns, sha):
    if _digest(path) != sha:
        raise ValueError(f"H calibration file changed: {path}")
    return path


def _file(path, sha):
    path = path.resolve(strict=True)
    stat = path.stat()
    return _checked(path, stat.st_size, stat.st_mtime_ns, sha)


def configure(cfg, calibration, series, directory, settings):
    """Validate the immutable fit, matching the complete round/series key, including nested paths."""
    if cfg.profile != "iso" or cfg.phases != 10:
        raise ValueError("H requires the 10-phase iso reconstruction grid")
    with calibration.open(encoding="utf-8-sig", newline="") as f:
        row, = [r for r in csv.DictReader(f) if r['series'].strip() == series]
    fields = {k.removeprefix('prior_h_'): v for k, v in row.items() if k.startswith('prior_h_')}
    if fields.get("model") != MODEL or fields.get("calibration") != "original_polynomial":
        raise ValueError(f"Missing H baseline calibration for {series}")
    base = calibration.parent
    bundle = _file(base / fields.pop('file'), fields.pop('sha256'))
    config = _file(base / fields.pop('config'), fields.pop('config_sha256'))
    model = json.loads(config.read_text(encoding="utf-8"))
    bank = _file(base / model["bank"], model["bank_sha256"])
    with np.load(bundle, allow_pickle=False) as z:
        meta = json.loads(str(z["spec"]))
        if (not np.array_equal(z['phase'], cfg.views['phase_10'])
                or z['tracks'].shape != (9, 600, 2) or z['points'].shape != (10, 9, 3)
                or z['row_den'].shape != z['row_max'].shape
                or not np.all(np.isfinite(z['tracks'])) or not np.all(z['row_den'] > 0)
                or not np.all(z['delta_energy'] > 0)):
            raise ValueError(f"Invalid H geometry or support in {bundle}")
    key = calibration.name.split("_")[0] + "/" + series
    if (model["model"] != MODEL or meta["series"] != key or meta["fields"] != fields
            or meta["poly"] != [float(row['poly_a'+i]) for i in "210"]
            or meta["view_sha256"] != cfg.signature['views_sha256']
            or meta["crop_sha256"] != _digest(Path(settings.external_metal_crop_csv))
            or meta['scale'] != cfg.scale or not np.array_equal(meta['source_center_zyx'], cfg.center)
            or (meta['seed_a'], meta['seed_b'], meta['fdk_gain']) != (cfg.seed_a, cfg.seed_b, cfg.fdk_gain)):
        raise ValueError(f"Wrong series or incompatible H calibration: {key}")
    ct = _fingerprints(directory / f'IM{p:05d}_ct.nii.gz' for p in heart.PHASES)
    if any(meta["ct"].get(k) != v[0] for k, v in ct.items()):
        raise ValueError(f"H source CT differs from calibration for {series}")
    scalars = {k: float(fields[k]) for k in ("beta", "alpha", "f", "g")}
    if not all(np.isfinite(v) and v > 0 for v in scalars.values()):
        raise ValueError(f"Invalid H coefficients for {series}")
    code = {name: _digest(Path(__file__).with_name(name))
            for name in ("prior_h.py", "prior_h_projection.py", "prior_h_transfer.py")}
    spec = dict(model=MODEL, series=key, case=fields['case'], mode="h", fields=fields, code_sha256=code,
                source_ct=ct, file=str(bundle), sha256=row["prior_h_sha256"],
                config=str(config), config_sha256=row["prior_h_config_sha256"],
                bank=str(bank), bank_sha256=model["bank_sha256"], kernel_sha256=_digest(LIBRARY),
                matched=bool(int(fields['matched'])), **scalars)
    return replace(cfg, factor=scalars["f"], image_gain=scalars["g"],
                   signature=dict(cfg.signature, contrast=spec))


def calibrated_lines(dynamic, material, region, delta, beta, alpha):
    """Keep the calibrated addition order. Apply beta only to Q and alpha only to D."""
    dynamic += np.float32(beta) * material
    full = dynamic.copy()
    full[region] = np.maximum(dynamic[region] + np.float32(alpha) * delta, 0)
    if not np.isfinite(full).all() or full.min() < 0:
        raise ValueError("Invalid H lines")
    return full


def _check_levels(original, clean, streak, prior, z, fields):
    """Same baseline tissue selection, before and after readout, at all 9 x 5 slices."""
    positions = z['points'][z['phase'].astype(int)-1].mean(0, dtype=np.float64)
    yy, xx = np.ogrid[:288, :288]
    readings = []
    for i, (cz, cy, cx) in enumerate(positions):
        rows = slice(round(cz)-2, round(cz)+3)
        r = np.hypot(yy-cy, xx-cx) * heart.PITCH
        core, near, ring = r <= 2.75, (r >= 13) & (r <= 25), (r >= 18) & (r <= 36)
        baseline = original[rows][:, near]
        mask = (baseline > .016) & (baseline < .029)
        if mask.sum() < 200:
            raise ValueError("Insufficient H background voxels")
        amp = float(np.sqrt(np.mean(np.square(streak[rows][:, ring], dtype='f8'))))
        item = []
        for vol, ref in ((clean, 'clean_check'), (prior, 'final_check')):
            fg = float(np.median(vol[rows][:, core]))
            bg = float(np.median(vol[rows][:, near][mask]))
            if not np.allclose([fg, bg, amp], z[ref][i], rtol=2e-5, atol=1e-9):
                raise ValueError(f"H {ref} measurement mismatch at level {i+1}: "
                                 f"{[fg, bg, amp]} vs {z[ref][i].tolist()}")
            item.append(fg-bg)
        readings.append([*item, amp])
    readings = np.array(readings)
    c, final = np.maximum(0, np.median(readings[:, :2], axis=0))
    rms = np.sqrt(np.mean(readings[:, 2]**2))
    target = [float(fields[k]) for k in ('c', 'final_c', 'a')]
    if not np.allclose([c, final, rms], target, rtol=2e-5, atol=1e-10):
        raise ValueError("H reconstruction disagrees with baseline calibration")
    return dict(clean_contrast=float(c), final_contrast=float(final), annular_rms=float(rms))


def reconstruct(scan, directory, paths, groups, polynomial, cfg):
    import cv2
    from prior_h_projection import project
    from prior_h_transfer import prepare_bank, residual, crop
    spec = cfg.signature["contrast"]
    fields = spec["fields"]
    model = json.loads(Path(spec['config']).read_text(encoding='utf-8'))
    with np.load(spec['file'], allow_pickle=False) as f:
        z = dict(f)
    meta = json.loads(str(z['spec']))
    if not np.array_equal(np.poly1d(meta['poly']).c, polynomial.c):
        raise ValueError("H polynomial changed")
    bank = _read_bank(spec)
    threads = cv2.getNumThreads()
    try:
        cv2.setNumThreads(1)
        # The stored reference is float64. The calibration rounds it before multiplication.
        shift = np.asarray(model["shift"], dtype=np.float32)
        dynamic, old, material = project(scan, paths, groups, z, meta, bank, shift)
        path = material[(slice(None),) + crop(z["roi_start"], z["roi_stop"])].copy()
        if not np.allclose(path.max(2), z['row_max'], rtol=0, atol=1e-5):
            raise ValueError("Enhanced path no longer matches fitted H masks")
        region, delta, projection_error = residual(z, dynamic, old, path, model["transfer"], prepare_bank(bank))
        del old, path
    finally:
        cv2.setNumThreads(threads)
    print(f"  H {spec['case']}: verified 600 projection energies, reconstructing Prior", flush=True)

    def anatomy(lines):
        return apply_reconstruction_calibration(pg._ram_lak(lines, scan, noise=False), polynomial)

    original = anatomy(dynamic)
    lines = calibrated_lines(dynamic, material, region, delta, spec["beta"], spec["alpha"])
    del material, delta
    clean = anatomy(dynamic)
    streak = pg._ram_lak(lines-dynamic, scan, noise=False)
    del dynamic
    change = pg._ram_lak(pg.noise_stack(lines, cfg), scan, noise=True)
    del lines
    noisy, result = pg.combine(clean, change, cfg)
    grain = noisy-clean
    prior = clean + streak + grain
    sd = float(np.std(grain, dtype='f8'))
    if (not np.isfinite(prior).all()
            or not np.isclose(sd, float(fields['grain_sd']), rtol=2e-5, atol=1e-10)):
        raise ValueError(f"H grain differs from calibration: {sd} vs {fields['grain_sd']}")
    measurements = _check_levels(original, clean, streak, prior, z, fields)
    result.update(model=MODEL, mode="h", detector_model="NC_PG_1", case=spec['case'], profile="iso",
                  calibration=fields['calibration'], matched=spec["matched"], status=fields["status"],
                  beta=spec['beta'], alpha=spec['alpha'], f=cfg.factor, g=cfg.image_gain,
                  g_source=fields["g_source"], flags=fields["flags"], grain_sd=sd,
                  streak_sd=float(np.std(streak, dtype='f8')), max_projection_error=projection_error,
                  target_rms=float(fields['target_a']), **measurements)
    return dict(prior_image_clean=clean, prior_noise_streak=streak,
                prior_noise_grain=grain, prior_image=prior), result
