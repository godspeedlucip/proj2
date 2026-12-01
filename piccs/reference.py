"""Reference-only path: independently project one Round 5 CT at every angle."""
from pathlib import Path

import numpy as np
import tifffile

from .fdk import fdk_rays, relative_l2, valid_fov, write_tiff
from .io import digest, fingerprint, load_json, save_json
from .operators import TigreOperators
from .run import software_state
from .sim import ANIMAL, SERIES, manifest_entry

GENERATION = "single_phase_full_angle_fdk_v1"


def calibrated_volume(image, calibration):
    hu = np.asarray(image.dataobj, dtype=np.float32)
    result = np.empty_like(hu, dtype=np.float32, order="C")
    polynomial = np.poly1d(calibration["polynomial_coefficients"])
    for lo in range(0, len(hu), 16):
        section = hu[lo:lo+16]
        mu = np.maximum(.02 * (1. + section / 1000.), 0.)
        mapped = polynomial(mu.astype(np.float64))
        result[lo:lo+16] = np.where(mapped < calibration["air_threshold"],
                                     calibration["air_value"], mapped)
    return result


def _get_source(case):
    root = Path(case["data_root"])
    base = root / "uniform_20_cycles" / "outputs"
    recon_p, ref_p = (base / mode / "manifest.json" for mode in ("recon", "gt"))
    recon, ref = load_json(recon_p), load_json(ref_p)
    a, b = (manifest_entry(m, root, case["key"]) for m in (recon, ref))
    keys = ("phase_files", "settings", "volume_shape_zyx", "original_voxel_spacing_mm_zyx")
    if any(a[key] != b[key] for key in keys):
        raise ValueError("Round 5 reference and acquisition provenance differ")
    if ref["attenuation_calibration"] != recon["attenuation_calibration"]:
        raise ValueError("Round 5 reference attenuation calibration drift")
    old = base / "gt" / ANIMAL / SERIES
    old_config = load_json(old / "gt_config.json")
    if old_config["settings"] != a["settings"]:
        raise ValueError("Round 5 reference settings differ from the selected acquisition")
    if set(a["phase_files"]) != {str(p) for p in case["phases"]}:
        raise ValueError("reference manifest does not cover the same phase labels")
    return a, old, old_config, recon["attenuation_calibration"]


def reference_operator(case, software):
    here = Path(__file__).parent
    return dict(detector_shape=case["shape"][1:], detector_spacing=case["detector_spacing"],
                fdk=case["fdk"], projection="Siddon", geometry_sha256=digest(case["rows"]),
                implementation={name: fingerprint(here / name)["sha256"]
                                for name in ("reference.py", "fdk.py", "operators.py")},
                software=software)


def verify_reference(case, phase, out_dir, *, software=None):
    """Write and fingerprint an independently regenerated same-phase FDK."""
    import nibabel as nib

    if case["kind"] != "sim-round5" or phase not in case["phases"]:
        raise ValueError("reference generation requires a phase from the Round 5 case")
    entry, old_dir, old_cfg, calibration = _get_source(case)
    path = Path(entry["phase_files"][str(phase)]).resolve()
    if path.parent != Path(entry["source_directory"]).resolve():
        raise ValueError("reference CT path is outside the matched series")
    source = fingerprint(path)
    expected = old_cfg["phase_files"][str(phase)]
    if (Path(expected["path"]).resolve() != path or expected["size"] != source["bytes"]
            or expected["mtime_ns"] != source["mtime_ns"]):
        raise ValueError(f"original source CT identity changed: phase {phase}")
    ids = list(range(case["shape"][0]))
    contract = dict(case=case["key"], phase=phase, generation=GENERATION, source=source,
                    calibration=calibration, settings=entry["settings"],
                    output_grid=case["output_grid"], fit_grid=case["fit_grid"],
                    view_ids=ids, operator=reference_operator(case, software or software_state()),
                    legacy_has_generation_metadata=(old_cfg.get("gt_generation") == GENERATION))
    signature = digest(contract)
    out = Path(out_dir)
    tif = out / f"phase_{phase:02d}_gt.tif"
    side = out / f"phase_{phase:02d}_gt.json"
    if tif.is_file() and side.is_file():
        previous = load_json(side)
        if (previous.get("signature") == signature and previous.get("tiff_sha256")
                == fingerprint(tif)["sha256"]):
            return previous
    image = nib.load(str(path))
    if (list(image.shape) != case["fit_grid"]["shape"] or not np.allclose(
            image.header.get_zooms()[:3], entry["original_voxel_spacing_mm_zyx"], atol=1e-6, rtol=0)):
        raise ValueError(f"reference CT grid mismatch: {path}")
    vol = calibrated_volume(image, calibration)
    ops = TigreOperators(case, case["fit_grid"])
    rays = np.empty(case["shape"], dtype=np.float32)
    for lo in range(0, len(ids), 32):
        subset = ids[lo:lo+32]
        rays[lo:lo+len(subset)] = ops.forward(vol, subset)
    del vol
    ref = fdk_rays(case, ids, case["output_grid"], rays)
    del rays
    ref[~valid_fov(case)] = 0
    write_tiff(tif, ref)
    error = None
    if phase == case["phases"][0] and (old_dir / tif.name).is_file():
        error = relative_l2(ref, tifffile.imread(old_dir / tif.name))
    result = dict(contract, signature=signature, tiff=tif.name, tiff_sha256=fingerprint(tif)["sha256"],
                  legacy_relative_l2=error)
    save_json(side, result)
    print(f"reference {phase:02d}: {GENERATION}; old TIFF relative L2={error}", flush=True)
    return result


def prepare_reference(case, out):
    out = Path(out)
    software = software_state()
    phases = [verify_reference(case, p, out, software=software) for p in case["phases"]]
    result = dict(case=case["key"], generation=GENERATION, output_grid=case["output_grid"],
                  phases={str(p["phase"]): p for p in phases})
    save_json(out / "reference.json", result)
    return out / "reference.json"
