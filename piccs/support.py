"""Prior-only support diagnostics; never access a held-out measurement."""
from pathlib import Path

import numpy as np

from .cases import grid, read_lines
from .fdk import fdk, output_volume, relative_l2
from .io import load_json, save_json, temporary
from .operators import TigreOperators
from .report import montage
from .run import artifact_complete, resolve_run
from .solver import residual


def support_scores(pred, measured):
    if pred.shape != measured.shape or pred.ndim != 3:
        raise ValueError("support probe arrays must align in VU by view")
    nv, nu = pred.shape[1:]
    center = np.zeros((nv,nu), bool)
    center[nv//4:nv-nv//4, nu//4:nu-nu//4] = True
    rim = np.ones((nv, nu), bool)
    v, u = max(nv // 10, 1), max(nu // 10, 1)
    rim[v:-v, u:-u] = False
    return dict(all=residual(pred, measured), center=residual(pred[:,center], measured[:,center]),
                detector_rim=residual(pred[:,rim], measured[:,rim]))


def diagnose_support(case_path, run_dir, out_dir, roi):
    case = load_json(case_path)
    run = load_json(resolve_run(run_dir) / "run.json")
    ids = run["fit_contract"]["fit_ids"]
    state = run["intensity_state"]
    folder = Path(run["fitting_prior"])
    out = Path(out_dir)
    if (run["case"] != case["key"] or run["fit_contract"]["fit_grid"] != case["fit_grid"]
            or not artifact_complete(folder, run["prior_signature"])
            or set(ids).intersection(run["heldout_ids"])):
        raise ValueError("support diagnostic requires a valid fitting prior")
    x = np.load(folder / "fit.npy", allow_pickle=False, mmap_mode="r")
    stride = max(1, len(ids)//24)
    selected = ids[::stride]
    lines, valid = read_lines(case, selected, state)
    if not valid.all():
        raise ValueError("unexpected invalid fitting rays")
    ops = TigreOperators(case, case["fit_grid"])
    scores = support_scores(ops.fit_forward(x, selected), lines)
    center = output_volume(case, x)
    with temporary(out / "fitting_prior_window.png") as tmp:
        montage({"prior": center}, case, roi, 0).save(tmp)
    result = dict(case=case["key"], view_ids=selected, fit_grid=case["fit_grid"],
                  output_grid=case["output_grid"], original=scores, expanded=None)
    if case["kind"] == "real":
        # Probe a wider grid even when high absolute residual could reflect
        # inconsistent gating rather than detector truncation.
        used = case["fit_grid"]
        bigger = grid([320,704,704], used["spacing_mm"], used["off_origin_mm"])
        wide = fdk(case, ids, bigger, state)
        estimate = TigreOperators(case, bigger).fit_forward(wide, selected)
        wide_score = support_scores(estimate, lines)
        center_wide = output_volume(dict(case, fit_grid=bigger), wide)
        result["expanded"] = dict(grid=bigger, score=wide_score,
              heart_window_relative_l2=relative_l2(center_wide, center),
              center_residual_delta=wide_score["center"]["relative"]-scores["center"]["relative"])
    save_json(out / "support.json", result)
    return result
