"""Run the frozen two-case experiment serially and record durable progress."""
from datetime import datetime, timezone
from pathlib import Path
import shutil
from time import perf_counter

from .cases import declare_case, write_case
from .evaluate import evaluate_case
from .fdk import check_baselines
from .io import digest, fingerprint, load_json, save_json, temporary
from .phantom import diagnose_phantom
from .reference import prepare_reference
from .run import reconstruct, resolve_run, software_state
from .support import diagnose_support


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _maybe(path):
    return load_json(path) if path.is_file() else None


def write_summary(runs):
    runs = Path(runs)
    state = _maybe(runs / "workflow.json") or {}
    sim, real = runs / "sim_round5", runs / "real_assumed"
    summary = ["# PICCS reproduction — local results", "",
               f"Workflow: **{state.get('status', 'not started')}**.",
               "", "Real projections use assumed phase groups, not independently measured gating.",
               "Smoke runs are excluded from formal comparisons.", ""]
    for stage, m in state.get("stages", {}).items():
        detail = f" — {m['seconds']:.1f} s" if "seconds" in m else ""
        summary.append(f"- {stage}: {m['status']}{detail}")
        if "error" in m:
            summary.append(f"  - {m['error']}")
    summary += ["", "## Verified case checks", "",
                "|Case|Prior FDK relative L2|Phase 1 FDK relative L2|"
                "Smoke outer-loop s|Smoke device peak MiB¹|Phase TIFF/metadata bytes|",
                "|---|---:|---:|---:|---:|---:|"]
    smoke = {}
    for name, folder in (("Round 5", sim), ("Real / assumed phases", real)):
        base = _maybe(folder / "baseline_check.json")
        if not base:
            continue
        errors = base["checks"]
        part = [name, f"{errors['prior']['relative_l2']:.3g}",
                f"{errors['phase1']['relative_l2']:.3g}"]
        try:
            path = resolve_run(folder / "smoke")
            side = load_json(path / "piccs_01" / "complete.json")
            h = load_json(path / "piccs_01" / "history.json")
            t = h["iterations"][0]["seconds"]
            smoke[folder.name] = t
            part.extend([f"{t:.2f}", str(side["resources"]["peak_device_mib"]),
                         str(side["persistent_bytes"])])
        except FileNotFoundError:
            part.extend(["pending"]*3)
        summary.append("|" + "|".join(part) + "|")
    summary.extend(["", "¹ Device-wide samples include other processes. Persistent bytes are for the "
                     "phase image and history; the shared fitting prior is separate."])
    if len(smoke) == 2:
        h = (smoke["sim_round5"] / 20 * 2100 + smoke["real_assumed"] / 28 * 2166) * 50 / 3600
        summary.append(f"Budget estimate: about {h:.0f} GPU hours if each phase takes all 50 "
                       "outer iterations (single-round extrapolation by view count; not measured total).")
    phantom = _maybe(runs / "phantom" / "diagnostics.json")
    if phantom:
        summary.append(f"Moving-sphere recovered X centers (mm): {phantom['recovered_centers_x_mm']}.")
        summary.append(f"Maximum sampled TIGRE relative adjoint discrepancy: "
                       f"{max(r['relative'] for r in phantom['relative_dot_errors']):.4%}.")
    complete_ref = _maybe(sim / "eval" / "reference" / "reference.json")
    sample_ref = _maybe(sim / "eval" / "reference" / "phase_01_gt.json")
    if sample_ref:
        summary.append(f"Independent Round 5 phase 1 versus old GT relative L2: "
                       f"{sample_ref['legacy_relative_l2']:.4g}. "
                       f"New reference manifest: {'complete' if complete_ref else 'pending'}.")
    support = _maybe(real / "support" / "support.json")
    if support and support["expanded"]:
        wide = support["expanded"]
        summary.append(f"Real fitting-support check: original center residual "
                       f"{support['original']['center']['relative']:.4f}; expanded "
                       f"{wide['score']['center']['relative']:.4f}; "
                       f"heart-window FDK relative L2 difference {wide['heart_window_relative_l2']:.4f}.")
    summary += ["", "## Formal comparisons", ""]
    stages = state.get("stages", {})
    sim_ready = not state or stages.get("round5_evaluation", {}).get("status") == "complete"
    real_ready = not state or stages.get("real_evaluation", {}).get("status") == "complete"
    ev = _maybe(sim / "eval" / "evaluation.json") if sim_ready else None
    if ev:
        summary.append("Round 5: equal-phase mean heart ROI rRMSE (%):")
        for r in ev["means"]:
            if r["region"] == "heart":
                summary.append(f"- {r['method']}: {r['rrmse_percent']} ({r['rrmse_percent_n']} phases)")
        degraded = [f"{r['baseline']}/phase {r['phase']}" for r in ev["degraded_phases"]
                    if r["region"] == "heart"]
        summary.append("- PICCS degradations by heart-ROI rRMSE: " + (", ".join(degraded) or "none"))
    else:
        summary.append("- Round 5: pending; no formal metric inferred from smoke.")
    ev = _maybe(real / "eval" / "evaluation.json") if real_ready else None
    if ev:
        summary.append("Real / assumed phases: independent holdout pooled residuals (483 fit / 117 held):")
        for r in ev["pooled"]:
            if r["partition"] == "heldout":
                summary.append(f"- {r['method']}: {r['relative']}; excluded rays {r['excluded']}")
    else:
        summary.append("- Real holdout scoring: pending; image truth is unavailable.")
    path = runs / "summary.md"
    with temporary(path) as tmp:
        tmp.write_text("\n".join(summary) + "\n", encoding="utf-8")
    return path


def run_workflow(data_root, runs, config_dir):
    runs, configs = Path(runs).resolve(), Path(config_dir).resolve()
    data_root = Path(data_root).resolve()
    cfg, smoke = configs / "paper_local.json", configs / "smoke_cuda.json"
    sim, real = runs / "sim_round5", runs / "real_assumed"
    pairs = (("sim-round5", sim), ("real", real))
    status = runs / "workflow.json"
    cases = {kind: declare_case(kind, data_root) for kind, _ in pairs}
    inputs = dict(data_root=str(data_root),
                  cases={kind: digest(case) for kind, case in cases.items()},
                  code={p.name: fingerprint(p)["sha256"] for p in Path(__file__).parent.glob("*.py")},
                  software=software_state(),
                  config={p.name: fingerprint(p)["sha256"] for p in (
                      cfg, smoke, *(configs / f"roi_{x.name}.json" for _,x in pairs))})
    signature = digest(inputs)
    old = _maybe(status) or {}
    if old.get("signature") not in (None, signature):
        # Starting fresh into the same reports directory would expose a mix
        # of results from the old and new experimental contracts.
        raise ValueError("workflow inputs changed; choose a new --out for a clean formal experiment")
    # Always revisit stages: status is not a receipt. Reconstruct/reference
    # validate their content and reuse good products, including checkpoints.
    m = dict(signature=signature, inputs=inputs, status="running", stages={}, updated_utc=utc_now())
    save_json(status, m)

    def stage(name, fn):
        start = perf_counter()
        m["stages"][name] = dict(status="running", started_utc=utc_now())
        m["updated_utc"] = utc_now()
        save_json(status, m)
        write_summary(runs)
        print(f"{m['updated_utc']} :: {name}", flush=True)
        try:
            fn()
        except BaseException as error:
            m["status"] = "failed"
            m["stages"][name].update(status="failed", error=repr(error))
            raise
        else:
            m["stages"][name]["status"] = "complete"
        finally:
            m["stages"][name]["seconds"] = perf_counter()-start
            m["updated_utc"] = utc_now()
            save_json(status, m)
            write_summary(runs)

    def gate():
        for kind, folder in pairs:
            check = check_baselines(cases[kind], folder)
            if not check["passed"]:
                raise RuntimeError(f"original-grid FDK baseline exceeds tolerance for {kind}")

    def assemble_cases():
        for kind, folder in pairs:
            write_case(cases[kind], folder)
            with temporary(folder / "roi.json") as tmp:
                shutil.copyfile(configs / f"roi_{folder.name}.json", tmp)

    def smoke_both():
        for _, folder in pairs:
            reconstruct(folder / "case.json", ["prior", "piccs"], [1], "all",
                        smoke, folder / "smoke")
            diagnose_support(folder / "case.json", folder / "smoke", folder / "support",
                             load_json(folder / "roi.json"))

    def phantom():
        if not diagnose_phantom(runs / "phantom")["passed"]:
            raise RuntimeError("TIGRE known-motion validation failed")

    methods = ("prior", "fdk", "tv", "piccs")
    stage("case_and_locked_roi", assemble_cases)
    stage("baseline_gate", gate)
    stage("cuda_known_motion_and_adjoint", phantom)
    stage("full_grid_one_round_and_support", smoke_both)
    stage("round5_reference", lambda: prepare_reference(load_json(sim/"case.json"), sim/"eval"/"reference"))
    stage("round5_main", lambda: reconstruct(sim/"case.json", methods, "all", "all", cfg, sim/"main"))
    stage("round5_alpha", lambda: reconstruct(sim/"case.json", ["piccs"], [1,2], "all", cfg, sim/"alpha",
                                               alphas=[i/10 for i in range(11)]))
    stage("round5_evaluation", lambda: evaluate_case(sim/"case.json", sim/"main", sim/"eval",
                                                    alpha_run=sim/"alpha"))
    stage("real_main", lambda: reconstruct(real/"case.json", methods, "all", "all", cfg, real/"main"))
    stage("real_holdout", lambda: reconstruct(real/"case.json", methods, "all", "every5", cfg, real/"holdout"))
    stage("real_evaluation", lambda: evaluate_case(real/"case.json", real/"main", real/"eval",
                                                     holdout_run=real/"holdout"))
    m["status"], m["updated_utc"] = "complete", utc_now()
    save_json(status, m)
    return write_summary(runs)
