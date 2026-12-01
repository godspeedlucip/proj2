"""Independent image and projection evaluation; no reference enters reconstruction."""
from collections import defaultdict
from pathlib import Path

import numpy as np
import tifffile

from .cases import groups, read_lines, split_views
from .fdk import valid_fov, write_tiff
from .io import digest, fingerprint, load_json, save_csv, save_json
from .operators import index_to_world
from .reference import GENERATION, prepare_reference, reference_operator
from .report import alpha_plots, cine, profile_plot, write_phase
from .run import artifact_complete, prepared_fit, product_signature, resolve_run
from .solver import residual

MAIN = ("prior", "fdk", "tv", "piccs")


def region_mask(grid, bounds):
    bounds = np.asarray(bounds, dtype=float)
    if bounds.shape != (2,3) or not np.isfinite(bounds).all() or np.any(bounds[1] < bounds[0]):
        raise ValueError("ROI bounds require ascending ZYX corners in mm")
    zz, yy, xx = [(axis >= lo) & (axis <= hi) for axis, lo, hi in zip(
        index_to_world(grid), bounds[0], bounds[1])]
    return zz[:, None, None] & yy[None, :, None] & xx[None, None, :]


def image_metrics(pred, target, valid, roi=None, value_range=None):
    if pred.shape != target.shape or pred.shape != valid.shape or (roi is not None and roi.shape != pred.shape):
        raise ValueError("unaligned image or mask")
    mask = valid if roi is None else valid & roi
    count = np.count_nonzero(mask)
    if not count:
        return dict(mae=None, rmse=None, rrmse_percent=None, count=0, reference_range=None,
                    reason="empty_roi")
    if value_range is None:
        extrema = (np.min(target, where=valid, initial=np.inf),
                   np.max(target, where=valid, initial=-np.inf))
        value_range = float(extrema[1]) - float(extrema[0])
    if not np.isfinite(value_range):
        raise ValueError("nonfinite reference range")
    sae = sse = 0.
    for lo in range(0, len(pred), 16):
        sl = slice(lo, lo+16)
        selected = mask[sl]
        delta = pred[sl][selected].astype(np.float64) - target[sl][selected]
        sae += float(np.abs(delta).sum())
        sse += float((delta*delta).sum())
    if not np.isfinite([sae,sse]).all():
        raise ValueError("nonfinite image metric")
    rmse = float(np.sqrt(sse / count))
    return dict(mae=sae/count, rmse=rmse, rrmse_percent=100*rmse/value_range if value_range else None,
                count=int(count), reference_range=value_range,
                reason="ok" if value_range else "constant_reference")


def sample_noise(x, selected):
    a = x[selected]
    if not np.isfinite(a).all():
        raise ValueError("nonfinite noise ROI")
    return float(np.std(a, ddof=1, dtype=np.float64)) if len(a) > 1 else None


def aggregate_residuals(rows):
    sse = sum(r["sse"] for r in rows)
    signal_sq = sum(r["signal_sq"] for r in rows)
    return dict(sse=sse, signal_sq=signal_sq, valid=sum(r["valid"] for r in rows),
                excluded=sum(r.get("excluded", 0) for r in rows),
                relative=float(np.sqrt(sse/signal_sq)) if signal_sq else None)


def _run(path, case, protocol, phases, methods):
    directory = resolve_run(path)
    m = load_json(directory / "run.json")
    fit, held = split_views(case["rows"], protocol)
    contract = m["fit_contract"]
    if (m["status"] != "complete" or m["case"] != case["key"] or m["protocol"] != protocol
            or m["phases"] != phases or set(m["methods"]) != set(methods)
            or m["prior_signature"] != digest(contract)
            or contract["fit_ids"] != fit or m["heldout_ids"] != held or set(fit) & set(held)
            or contract["geometry"] != digest([case["rows"][i] for i in fit])
            or m["heldout_geometry_sha256"] != digest([case["rows"][i] for i in held])
            or contract["output_grid"] != case["output_grid"]
            or contract["fit_grid"] != case["fit_grid"]
            or contract["detector_spacing"] != case["detector_spacing"]
            or contract["detector_shape"] != case["shape"][1:]
            or contract["fdk"] != case["fdk"]):
        raise ValueError(f"run is incomplete or has a different case, grid, or view protocol: {directory}")
    state, rays = prepared_fit(case, fit)
    if (state != m["intensity_state"] or state != contract["intensity_state"]
            or rays != contract["fitting_ray_sha256"]):
        raise ValueError(f"fitting measurements have changed: {directory}")
    return directory, m, groups(case["rows"], fit), groups(case["rows"], held), case


def _item(run, label, phase):
    directory, m, fits, held, case = run
    item = directory / m["products"][label]
    expected_fit = fits[phase] if label != "prior" else m["fit_contract"]["fit_ids"]
    expected_held = held.get(phase, []) if label != "prior" else m["heldout_ids"]
    method, *suffix = label.split(":")
    settings = None
    if method in {"tv","piccs"}:
        alpha = (0.0 if method == "tv" else
                 (float(suffix[1]) if len(suffix) == 2 else m["config"]["alpha"]))
        settings = dict(m["config"], alpha=alpha)
    signature = product_signature(case, m["prior_signature"], method, settings,
                                  expected_fit, expected_held)
    side = load_json(item / "complete.json")
    if (not artifact_complete(item, signature) or side["configuration"] != settings
            or side["fit_ids"] != expected_fit
            or side["heldout_prediction_ids"] != expected_held
            or side["intensity_state"] != m["intensity_state"]
            or side["fit_grid"] != m["fit_contract"]["fit_grid"]
            or side["output_grid"] != m["fit_contract"]["output_grid"]):
        raise ValueError(f"invalid or mismatched product receipt: {item}")
    return item


def _volume(path, grid):
    x = tifffile.memmap(path, mode="r")
    if x.shape != tuple(grid["shape"]) or x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError(f"output shape, dtype, or values do not match geometry: {path}")
    return x


def _masks(case, roi, out):
    valid = valid_fov(case)
    if case.get("valid_mask"):
        v = tifffile.imread(case["valid_mask"])
        if v.shape != valid.shape:
            raise ValueError("valid mask shape differs from output geometry")
        valid &= v.astype(bool)
    grid = case["output_grid"]
    heart = region_mask(grid, roi["heart_box_zyx_mm"]) & valid
    uniform = region_mask(grid, roi["uniform_box_zyx_mm"]) & valid
    for name, mask in (("valid", valid), ("heart", heart), ("uniform", uniform)):
        write_tiff(Path(out) / f"{name}_mask.tif", mask.astype(np.uint8))
    save_json(Path(out) / "roi.json", roi)
    return valid, heart, uniform


def _means(rows, group, keys):
    results = []
    for g in sorted({tuple(r[k] for k in group) for r in rows}):
        section = [r for r in rows if tuple(r[k] for k in group) == g]
        mean = dict(zip(group, g))
        mean["phases"] = len(section)
        for k in keys:
            data = [r[k] for r in section if r[k] is not None]
            mean[k] = float(np.mean(data)) if data else None
            mean[k+"_n"] = len(data)
        results.append(mean)
    return results


def _require_same_experiment(a, b, ignore_config=()):
    cfg = lambda m: {k:v for k,v in m["config"].items() if k not in ignore_config}
    if (cfg(a) != cfg(b) or a["fit_contract"]["code"] != b["fit_contract"]["code"]
            or a["fit_contract"]["software"] != b["fit_contract"]["software"]):
        raise ValueError("runs were created with different reconstruction settings or environments")


def _require_main_paper(run):
    from dataclasses import asdict
    from .solver import SolverConfig
    config = asdict(SolverConfig())
    if run[1]["config"] != config:
        raise ValueError("formal evaluation requires the frozen paper settings, not a smoke run")


def evaluate_sim(run_dir, reference_manifest, roi_spec, out_dir=None, alpha_run=None):
    initial = resolve_run(run_dir)
    case = load_json(load_json(initial / "run.json")["case_path"])
    out = Path(out_dir or (initial / "evaluation"))
    main = _run(initial, case, "all", case["phases"], MAIN)
    _require_main_paper(main)
    reference_manifest = Path(reference_manifest)
    ref = load_json(reference_manifest)
    if (ref["case"] != case["key"] or ref["generation"] != GENERATION
            or ref["output_grid"] != case["output_grid"]
            or set(ref["phases"]) != {str(p) for p in case["phases"]}):
        raise ValueError("reference manifest does not match the full Round 5 case")
    grid = case["output_grid"]
    valid, heart, uniform = _masks(case, roi_spec, out)
    rows, paired, sweep, frames = [], [], [], []
    measures = ("mae", "rmse", "rrmse_percent")
    label = "Round 5 simulated pig heart"
    alpha = None
    if alpha_run is not None:
        alpha = _run(alpha_run, case, "all", [1,2], ("piccs",))
        _require_same_experiment(main[1], alpha[1])
        if alpha[1]["alphas"] != [i/10 for i in range(11)]:
            raise ValueError("alpha run must cover 0.0 to 1.0 by 0.1")
    for phase in case["phases"]:
        record = ref["phases"][str(phase)]
        target_path = reference_manifest.parent / record["tiff"]
        if (record["phase"] != phase or record["case"] != case["key"]
                or record["generation"] != GENERATION or record["output_grid"] != grid
                or record["operator"] != reference_operator(case, main[1]["fit_contract"]["software"])
                or record["signature"] != digest({k: v for k, v in record.items()
                     if k not in {"signature", "tiff", "tiff_sha256", "legacy_relative_l2"}})
                or fingerprint(target_path)["sha256"] != record["tiff_sha256"]):
            raise ValueError(f"unverified reference phase {phase}")
        target = _volume(target_path, grid)
        spread = float(np.max(target, where=valid, initial=-np.inf)) - float(
            np.min(target, where=valid, initial=np.inf))
        results, vols = {}, {}
        for method in MAIN:
            key = method if method == "prior" else f"{method}:{phase:02d}"
            vols[method] = x = _volume(_item(main, key, phase) / "image.tif", grid)
            noise = sample_noise(x, uniform)
            for reg, mask in (("full", valid), ("heart", heart)):
                m = image_metrics(x, target, valid, mask, spread)
                results[method, reg] = m
                rows.append(dict(case_label=label, phase=phase, method=method, region=reg,
                                 noise_sd=noise, **m))
        for base in ("prior","fdk","tv"):
            for reg in ("full","heart"):
                delta = {key: (results["piccs",reg][key]-results[base,reg][key]
                               if results["piccs",reg][key] is not None and
                               results[base,reg][key] is not None else None) for key in measures}
                paired.append(dict(case_label=label, phase=phase, baseline=base, region=reg,
                                   degraded=(delta["rrmse_percent"] > 0
                                             if delta["rrmse_percent"] is not None else None), **delta))
        vols["reference"] = target
        frame, pr = write_phase(out / "main", vols, case, roi_spec, phase, label)
        profile_plot(out / "main", pr, phase, f"Round 5 | Phase {phase:02d} | fixed heart edge")
        frames.append(frame)
        if alpha is not None and phase in alpha[1]["phases"]:
            for a in alpha[1]["alphas"]:
                x = _volume(_item(alpha, f"piccs:{phase:02d}:{a:.12g}", phase) / "image.tif", grid)
                noise = sample_noise(x, uniform)
                for reg, mask in (("full", valid), ("heart", heart)):
                    sweep.append(dict(case_label=label, phase=phase, alpha=a, region=reg, noise_sd=noise,
                                      **image_metrics(x,target,valid,mask,spread)))
                if a in (0.,.5,1.):
                    write_phase(out / "alpha_examples" / f"a{a:.1f}",
                                {"PICCS":x, "reference":target}, case, roi_spec, phase, label)
        del vols, x, target
    cine(out / "main", frames)
    summary = _means(rows, ("method","region"), (*measures, "noise_sd"))
    deltas = _means(paired, ("baseline","region"), measures)
    save_csv(out / "image_metrics.csv", rows)
    save_csv(out / "equal_phase_means.csv", summary)
    save_csv(out / "paired_piccs_minus_baseline.csv", paired)
    save_csv(out / "paired_equal_phase_means.csv", deltas)
    if sweep:
        save_csv(out / "alpha_metrics.csv", sweep)
        alpha_plots(out, sweep)
    save_json(out / "evaluation.json", dict(case=case["key"], label=label, means=summary,
              reference=str(reference_manifest), main_run=str(main[0]),
              alpha_run=str(alpha[0]) if alpha else None, paired_means=deltas,
              degraded_phases=[r for r in paired if r["degraded"]]))
    return out / "evaluation.json"


def evaluate_real(main_dir, heldout_dir, roi_spec, out_dir=None):
    initial = resolve_run(main_dir)
    case = load_json(load_json(initial / "run.json")["case_path"])
    out = Path(out_dir or (initial / "evaluation"))
    main = _run(initial, case, "all", case["phases"], MAIN)
    test = _run(heldout_dir, case, "every5", case["phases"], MAIN)
    _require_main_paper(main)
    _require_same_experiment(main[1], test[1])
    if (case["mapping_is_simulation_assumption"] and
            (len(test[1]["fit_contract"]["fit_ids"]), len(test[1]["heldout_ids"])) != (483,117)):
        raise ValueError("assumed real protocol must have 483 fit / 117 held-out views")
    _, _, uniform = _masks(case, roi_spec, out)
    label = ("实采投影／假设相位" if case["mapping_is_simulation_assumption"] else "实采投影／实测门控")
    fit_grid, grid = case["fit_grid"], case["output_grid"]
    if fit_grid == grid:
        raise ValueError("real prediction must use an expanded support")
    rows, image_rows = [], []
    by_group = defaultdict(list)
    prior_held = _item(test, "prior", case["phases"][0]) / "heldout_predictions.npz"
    with np.load(prior_held, allow_pickle=False) as prior_prediction:
        prior_ids = prior_prediction["ids"].tolist()
        prior_rays = prior_prediction["lines"]
    if prior_ids != test[1]["heldout_ids"]:
        raise ValueError("prior predictions do not match all global holdout IDs")
    index = {i:j for j,i in enumerate(prior_ids)}
    frames = {m[1]["protocol"]: [] for m in (main,test)}
    for run in (main, test):
        protocol = run[1]["protocol"]
        for phase in case["phases"]:
            hids = run[3].get(phase, [])
            if hids:
                measured, mask = read_lines(case, hids, test[1]["intensity_state"])
                excluded = int(mask.size - mask.sum())
            vols = {}
            for method in MAIN:
                key = "prior" if method == "prior" else f"{method}:{phase:02d}"
                path = _item(run, key, phase)
                fit_item = load_json(path / "fit_scores.json")[str(phase if method == "prior" else 0)]
                fits = run[2][phase]
                if fit_item["valid"] != len(fits) * case["shape"][1] * case["shape"][2]:
                    raise ValueError("unexpected excluded fitting rays")
                for name, stats, ids in [("fit", dict(fit_item, excluded=0), fits)]:
                    rows.append(dict(case_label=label, protocol=protocol, method=method, phase=phase,
                                     partition=name, views=len(ids), **stats))
                    by_group[protocol,method,name].append(stats)
                if hids:
                    if method == "prior":
                        pred = prior_rays[[index[i] for i in hids]]
                    else:
                        with np.load(path / "heldout_predictions.npz", allow_pickle=False) as pack:
                            if pack["ids"].tolist() != hids:
                                raise ValueError(f"invalid held-out prediction IDs: {path}")
                            pred = pack["lines"]
                    if pred.shape != measured.shape or not np.isfinite(pred).all():
                        raise ValueError(f"invalid held-out prediction values: {path}")
                    stats = dict(residual(pred, measured, mask), excluded=excluded)
                    rows.append(dict(case_label=label, protocol=protocol, method=method, phase=phase,
                                     partition="heldout", views=len(hids), **stats))
                    by_group[protocol,method,"heldout"].append(stats)
                vols[method] = volume = _volume(path / "image.tif", grid)
                image_rows.append(dict(case_label=label, protocol=protocol, method=method, phase=phase,
                                       noise_sd=sample_noise(volume, uniform), mae=None, rmse=None,
                                       rrmse_percent=None, absolute_motion_error=None, reason="no_phase_truth"))
            phase_dir = out / protocol
            frame, pr = write_phase(phase_dir, vols, case, roi_spec, phase, label)
            profile_plot(phase_dir, pr, phase, f"Real projections | assumed phase {phase:02d}"
                         if case["mapping_is_simulation_assumption"] else f"Real projections | phase {phase:02d}")
            frames[protocol].append(frame)
            del vols, volume
    for protocol, pictures in frames.items():
        cine(out / protocol,pictures)
    summary = [dict(case_label=label, protocol=proto, method=m, partition=p, **aggregate_residuals(stats))
               for (proto,m,p),stats in by_group.items()]
    save_csv(out / "projection_residuals.csv", rows)
    save_csv(out / "pooled_residuals.csv", summary)
    save_csv(out / "image_noise.csv", image_rows)
    save_json(out / "evaluation.json", dict(case=case["key"], label=label, pooled=summary,
              main_run=str(main[0]), holdout_run=str(test[0]),
              fit_ids=test[1]["fit_contract"]["fit_ids"], heldout_ids=test[1]["heldout_ids"],
              intensity_state=test[1]["intensity_state"], truth_available=False))
    return out / "evaluation.json"


def evaluate_case(case_path, run_dir, out, roi_path=None, *, alpha_run=None, holdout_run=None, verify=False):
    p = Path(case_path).resolve()
    case = load_json(p)
    run_meta = load_json(resolve_run(run_dir) / "run.json")
    if Path(run_meta["case_path"]).resolve() != p:
        raise ValueError("--case and reconstruction run use different case manifests")
    roi = load_json(roi_path or (p.parent / "roi.json"))
    if case["kind"] == "sim-round5" and holdout_run is None:
        reference = Path(out) / "reference"
        path = prepare_reference(case, reference) if verify else reference / "reference.json"
        return evaluate_sim(run_dir, path, roi, out, alpha_run)
    if case["kind"] == "real" and holdout_run is not None and alpha_run is None and not verify:
        return evaluate_real(run_dir, holdout_run, roi, out)
    raise ValueError("use a Round 5 run or a real main run plus --holdout-run")
