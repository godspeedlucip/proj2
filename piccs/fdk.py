"""FDK on either the original output grid or the larger fitting support."""
from pathlib import Path

import numpy as np
import tifffile

from .cases import fit_intensity, groups, read_lines
from .io import save_json, temporary
from .operators import export_volume, index_to_world, make_geometry


def pad_detector(rays, padding):
    v, u = padding
    nv, nu = rays.shape[1:]
    if not 0 <= v <= nv or not 0 <= u <= nu:
        raise ValueError("invalid detector padding")
    if not v and not u:
        return np.ascontiguousarray(rays, dtype=np.float32)
    # Generator convention: reverse the leading edge, repeat the trailing block
    # in acquisition order. Index separably but allocate only one padded stack.
    vv = np.r_[np.arange(v - 1, -1, -1), np.arange(nv), np.arange(nv - v, nv)]
    uu = np.r_[np.arange(u - 1, -1, -1), np.arange(nu), np.arange(nu - u, nu)]
    out = np.empty((len(rays), len(vv), len(uu)), dtype=np.float32)
    for i, ray in enumerate(rays):
        out[i] = ray[np.ix_(vv, uu)]
    return out


def valid_fov(case, grid=None):
    grid = case["output_grid"] if grid is None else grid
    if case["kind"] != "sim-round5":
        return np.ones(grid["shape"], dtype=bool)
    reference = case["rows"][0]
    object_fov = (np.asarray(case["shape"][1:]) * case["detector_spacing"]
                  * reference["dso"] / reference["dsd"])
    z, y, x = index_to_world(grid)
    shrink = case["fdk"]["mask_shrink"]
    rad_y, rad_x = object_fov[1] / 2 - shrink * np.asarray(grid["spacing_mm"][1:]) / 2
    if min(rad_y, rad_x) <= 0:
        raise ValueError("nonpositive simulated FOV radius")
    disk = (y[:, None] / rad_y)**2 + (x[None, :] / rad_x)**2 <= 1
    return (np.abs(z)[:, None, None] <= object_fov[0] / 2) & disk[None]


def fdk_rays(case, ids, grid, rays):
    from tigre.algorithms import fdk as tigre_fdk

    spec = case["fdk"]
    padding = spec["padding"]
    geometry = make_geometry(case, ids, grid, padding)
    padded = pad_detector(rays, padding)
    rec = tigre_fdk(padded, geometry, geometry.angles, filter=spec["filter"],
                    dowang=spec["dowang"])
    if rec.shape != tuple(grid["shape"]) or not np.isfinite(rec).all():
        raise RuntimeError(f"{case['key']}: invalid FDK result")
    return rec


def fdk(case, ids, grid, intensity_state):
    lines, valid = read_lines(case, ids, intensity_state)
    if not valid.all():
        raise ValueError(f"{case['key']}: FDK input includes invalid fitting rays")
    del valid
    rec = fdk_rays(case, ids, grid, lines)
    if grid == case["output_grid"] and case["kind"] == "sim-round5":
        rec[~valid_fov(case)] = 0
    return rec


def output_volume(case, x):
    y = export_volume(x, case["fit_grid"], case["output_grid"])
    if case["kind"] == "sim-round5":
        y[~valid_fov(case)] = 0
    return y


def write_tiff(path, x):
    with temporary(path) as scratch:
        tifffile.imwrite(scratch, x, photometric="minisblack", metadata={"axes": "ZYX"})


def relative_l2(result, reference):
    if result.shape != reference.shape or not np.isfinite(result).all() or not np.isfinite(reference).all():
        raise ValueError("comparison requires aligned finite arrays")
    delta2 = ref2 = 0.
    for a, b in zip(result, reference):
        b = b.astype(np.float64)
        d = a.astype(np.float64) - b
        delta2 += float(np.sum(d*d))
        ref2 += float(np.sum(b*b))
    if not ref2:
        raise ValueError("relative L2 undefined for all-zero reference")
    return float(np.sqrt(delta2 / ref2))


def check_baselines(case, out_dir, threshold=1e-3):
    out = Path(out_dir)
    fit = case["protocols"]["all"]["fit_ids"]
    state = fit_intensity(case, fit)
    first = groups(case["rows"], fit)[case["phases"][0]]
    result = dict(case=case["key"], threshold=threshold, checks={})
    for name, ids in (("prior", fit), ("phase1", first)):
        image = fdk(case, ids, case["output_grid"], state)
        ref = tifffile.imread(case["baseline"][name])
        error = relative_l2(image, ref)
        result["checks"][name] = dict(relative_l2=error, passed=error <= threshold,
                                      reference=case["baseline"][name], ids=ids)
        print(f"{case['key']} {name}: relative L2 = {error:.8g}", flush=True)
        del image, ref
    result["passed"] = all(v["passed"] for v in result["checks"].values())
    save_json(out / "baseline_check.json", result)
    return result
