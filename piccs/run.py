"""Resumable reconstruction with fit-only signatures and phase receipts."""
from dataclasses import asdict, replace
import hashlib
import json
from importlib import metadata
import os
from pathlib import Path
import platform
import shutil
from time import perf_counter

import numpy as np

from . import __version__
from .cases import checked_ids, fit_intensity, groups, open_rays, read_lines, split_views
from .fdk import fdk, output_volume, write_tiff
from .io import digest, fingerprint, load_json, save_json, temporary
from .operators import TigreOperators
from .resources import Monitor
from .solver import SolverConfig, residual, solve_phase

METHODS = ("prior", "fdk", "tv", "piccs")


def prepared_fit(case, fit_ids):
    ids = checked_ids(case, fit_ids)
    state = fit_intensity(case, ids)
    sha = hashlib.sha256()
    raw = open_rays(case)
    for i in ids:
        a = np.ascontiguousarray(raw[i], dtype=raw.dtype.newbyteorder("<"))
        if case["domain"] == "line_integral" and not np.isfinite(a).all():
            raise ValueError(f"{case['key']}: nonfinite fitting rays in view {i}")
        sha.update(a)
    return state, sha.hexdigest()


def software_state():
    versions = {}
    for name in ("numpy", "scipy", "tifffile", "tigre", "pytigre", "torch"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    from tigre.utilities.gpu import getGpuNames
    import tigre
    binary = {}
    import importlib.util
    for module in ("_Ax", "_Atb"):
        spec = importlib.util.find_spec(module)
        if spec is not None and spec.origin and Path(spec.origin).is_file():
            binary[module] = fingerprint(spec.origin)["sha256"]
    return dict(piccs=__version__, python=platform.python_version(), platform=platform.system(),
                versions=versions, gpu=getGpuNames(), tigre_binary_sha256=binary,
                tigre_module_version=getattr(tigre, "__version__", None))


def source_hash():
    here = Path(__file__).resolve().parent
    return digest({name: fingerprint(here / name)["sha256"]
                   for name in ("cases.py", "run.py", "operators.py", "solver.py", "tv.py", "fdk.py")})


def artifact_complete(directory, signature=None):
    directory = Path(directory)
    try:
        record = load_json(directory / "complete.json")
        return ((signature is None or record["signature"] == signature) and bool(record["files"])
                and all((directory / n).is_file() and (directory / n).stat().st_size == size
                        for n, size in record["files"].items()))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def finish(directory, meta, names):
    meta["files"] = {name: (directory / name).stat().st_size for name in names}
    meta["persistent_bytes"] = sum(meta["files"].values())
    save_json(directory / "complete.json", meta)


def resolve_run(path):
    p = Path(path).resolve()
    if (p / "run.json").is_file():
        return p
    return p / load_json(p / "active.json")["run"]


def product_signature(case, prior_signature, method, settings, ids, hids):
    # Pure TV is PICCS at alpha=0 with identical inputs and can share the cache.
    cfg = asdict(settings) if isinstance(settings, SolverConfig) else settings
    return digest(dict(algo="iterative" if cfg is not None else method, cfg=cfg,
                       prior=prior_signature, fit_ids=ids, predicted_ids=hids,
                       predicted_geometry=digest([case["rows"][i] for i in hids])))


def _copy_artifact(source, dest, signature):
    if artifact_complete(dest, signature):
        return
    files = load_json(source / "complete.json")["files"]
    for name in files:
        with temporary(dest / name) as tmp:
            try:
                os.link(source / name, tmp)
            except OSError:
                shutil.copyfile(source / name, tmp)
    with temporary(dest / "complete.json") as tmp:
        shutil.copyfile(source / "complete.json", tmp)


def _write_prior(case, base, fit, state, prior_sig, monitor):
    cache = base / "fitting-prior"
    if artifact_complete(cache, prior_sig):
        return cache
    with Monitor(monitor) as stats:
        prior = fdk(case, fit, case["fit_grid"], state)
        with temporary(cache / "fit.npy") as tmp:
            np.save(tmp, prior, allow_pickle=False)
        write_tiff(cache / "image.tif", output_volume(case, prior))
    finish(cache, dict(signature=prior_sig, fit_ids=fit, intensity_state=state,
                       fit_grid=case["fit_grid"], output_grid=case["output_grid"],
                       resources=stats.result()), ("fit.npy", "image.tif"))
    return cache


def _write_product(case, cache, sig, prior, method, solver_config, ids, hids,
                   fit_by_phase, held_by_phase, state, monitor):
    if artifact_complete(cache, sig):
        print(f"reuse {cache.name}", flush=True)
        return
    start = perf_counter()
    ops = TigreOperators(case, case["fit_grid"])
    checkpoint = cache / "checkpoint.npz"
    histories, resume = [], None
    names = ["image.tif"]
    if solver_config is not None and checkpoint.is_file():
        try:
            with np.load(checkpoint, allow_pickle=False) as data:
                manifest = json.loads(data["metadata"].item())
                if manifest["signature"] == sig:
                    histories = manifest["iterations"]
                    resume = data["x"], list(histories), manifest["consecutive_small_changes"]
        except (OSError, ValueError, KeyError):
            print(f"{cache.name} checkpoint unreadable; restarting phase", flush=True)
    with Monitor(monitor) as stats:
        if method == "prior":
            vol = prior
        elif method == "fdk":
            vol = fdk(case, ids, case["fit_grid"], state)
        else:
            y, valid = read_lines(case, ids, state)
            def round_done(row):
                histories.append(row)
                save_json(cache / "progress.json", {"iterations": histories,
                                                    "termination": "in_progress"})
                print(f"{cache.name} round {row['outer']:02d}: "
                      f"residual={row['residual_after_tv']['relative']} "
                      f"change={row['relative_change']:.5g} time={row['seconds']:.2f}s", flush=True)
            def checkpoint_round(x, history, count):
                if len(history) % 5 == 0:
                    meta = dict(signature=sig, iterations=history, consecutive_small_changes=count)
                    with temporary(checkpoint) as tmp:
                        np.savez(tmp, x=x, metadata=json.dumps(meta, allow_nan=False))
            try:
                vol, log = solve_phase(y, ids, ops, prior, case["fit_grid"]["spacing_mm"],
                                       solver_config, valid=valid, on_round=round_done,
                                       resume=resume, on_checkpoint=checkpoint_round)
            except (RuntimeError, FloatingPointError, ValueError) as exc:
                save_json(cache / "failure.json", dict(termination="numerical_or_runtime_failure",
                                                       error=repr(exc), iterations=histories))
                raise
            save_json(cache / "history.json", log)
            names.append("history.json")
            del y, valid
        if case["kind"] == "real":
            fit_scores = {}
            actual = (fit_by_phase if method == "prior" else {0: ids})
            for p, view_ids in actual.items():
                fit_lines, mask = read_lines(case, view_ids, state)
                fit_scores[str(p)] = residual(ops.fit_forward(vol, view_ids), fit_lines, mask)
            save_json(cache / "fit_scores.json", fit_scores)
            names.append("fit_scores.json")
            if hids:
                held_pred = ops.fit_forward(vol, hids)
                with temporary(cache / "heldout_predictions.npz") as tmp:
                    np.savez(tmp, ids=np.asarray(hids), lines=held_pred)
                names.append("heldout_predictions.npz")
                del held_pred
        write_tiff(cache / "image.tif", output_volume(case, vol))
    info = dict(signature=sig, method=method, fit_ids=ids, heldout_prediction_ids=hids,
                intensity_state=state, fit_grid=case["fit_grid"], output_grid=case["output_grid"],
                configuration=asdict(solver_config) if solver_config else None,
                resources=stats.result(), seconds=perf_counter()-start)
    finish(cache, info, names)
    (cache / "progress.json").unlink(missing_ok=True)
    (cache / "failure.json").unlink(missing_ok=True)
    checkpoint.unlink(missing_ok=True)


def reconstruct(case_path, methods, phases, protocol, config_path, out_dir, *, alphas=None, monitor=True):
    case_path, out = Path(case_path).resolve(), Path(out_dir).resolve()
    case = load_json(case_path)
    config = SolverConfig(**load_json(config_path))
    requested = list(dict.fromkeys(methods))
    if not requested or not set(requested).issubset(METHODS):
        raise ValueError(f"methods must be chosen from {METHODS}")
    phases = case["phases"] if phases == "all" else list(phases)
    if not phases or not set(phases).issubset(case["phases"]) or len(phases) != len(set(phases)):
        raise ValueError(f"{case['key']}: invalid or duplicate phases")
    if alphas is not None:
        if requested != ["piccs"] or not alphas or len(alphas) != len(set(alphas)):
            raise ValueError("alpha sweep requires only PICCS and distinct alpha values")
        for alpha in alphas:
            replace(config, alpha=alpha)  # validate before producing anything
    fit, held = split_views(case["rows"], protocol)
    declared = case["protocols"][protocol]
    if fit != declared["fit_ids"] or held != declared["heldout_ids"] or set(fit).intersection(held):
        raise ValueError(f"{case['key']}: view protocol manifest mismatch")
    fit_phase, held_phase = groups(case["rows"], fit), groups(case["rows"], held)
    state, measured_hash = prepared_fit(case, fit)
    software = software_state()
    fit_contract = dict(case=case["key"], protocol=protocol, fit_ids=fit,
                        fitting_ray_sha256=measured_hash, intensity_state=state,
                        geometry=digest([case["rows"][i] for i in fit]),
                        detector_spacing=case["detector_spacing"], detector_shape=case["shape"][1:],
                        fit_grid=case["fit_grid"], output_grid=case["output_grid"], fdk=case["fdk"],
                        software=software, code=source_hash())
    prior_sig = digest(fit_contract)
    held_geometry = digest([case["rows"][i] for i in held])
    run_sig = digest(dict(prior=prior_sig, config=asdict(config), phases=phases, methods=requested,
                          alphas=alphas, held_ids=held, held_geometry=held_geometry))
    cache_base = out.parent / "_cache" / prior_sig
    run = out / run_sig[:16]
    side = dict(schema=1, case=case["key"], case_path=str(case_path), run_signature=run_sig,
                protocol=protocol, fit_contract=fit_contract, prior_signature=prior_sig,
                heldout_ids=held, heldout_geometry_sha256=held_geometry, intensity_state=state,
                config=asdict(config), methods=requested, phases=phases, alphas=alphas,
                products={}, status="running")
    save_json(run / "run.json", side)
    save_json(out / "active.json", {"run": run.name, "signature": run_sig})
    entries = []
    if "prior" in requested:
        entries.append(("prior", "prior", None, fit, held))
    for m in [name for name in requested if name != "prior"]:
        for p in phases:
            settings = [None] if m == "fdk" else ([replace(config, alpha=0.)] if m == "tv"
                        else [replace(config, alpha=a) for a in (alphas or [config.alpha])])
            for s in settings:
                label = f"{m}:{p:02d}" + (f":{s.alpha:.12g}" if alphas is not None else "")
                entries.append((label, m, s, fit_phase[p], held_phase.get(p, [])))
    prior_dir = _write_prior(case, cache_base, fit, state, prior_sig, monitor)
    prior = np.load(prior_dir / "fit.npy", mmap_mode="c", allow_pickle=False)
    side["fitting_prior"] = str(prior_dir)
    for label, method, s, ids, hids in entries:
        sig = product_signature(case, prior_sig, method, s, ids, hids)
        item = cache_base / ("product-" + sig[:20])
        name = label.replace(":", "_")
        print(f"{case['key']} {protocol} {label} {item.name}", flush=True)
        _write_product(case, item, sig, prior, method, s, ids, hids,
                       fit_phase, held_phase, state, monitor)
        dest = run / name
        _copy_artifact(item, dest, sig)
        side["products"][label] = name
        save_json(run / "run.json", side)
    side["status"] = "complete"
    save_json(run / "run.json", side)
    return run
