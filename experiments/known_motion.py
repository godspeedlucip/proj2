from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace
from time import perf_counter

import numpy as np
import torch

from rstar4d.simulation.reference import TigreTool

from rstar_marvel.bridge import Grid, PullField, compose_prior
from rstar_marvel.cache import _json
from rstar_marvel.case import Gate, ViewTable
from rstar_marvel.host import Ablation, load_parent, predict_host
from rstar_marvel.infer import diagnostic_routes
from rstar_marvel.prepare import Calibration, ContributionPreparer, sum_error
from rstar_marvel.tigre_fdk import TigreFDK
from rstar_marvel.windows import ShortScan, TARGET_PHASES, select_windows

from .evaluate import ProfileSpec, phase_metrics


def run(output, checkpoint, *, device="cuda", view_count=600, save_caches=False):
    import tigre

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    torch.set_num_threads(2)
    if torch.device(device).type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    shape = (8, 24, 24)
    grid = Grid.diagonal(shape, (1., 1., 1.), tuple(-(n - 1) / 2 for n in shape))
    phantom_voxels = np.moveaxis(np.indices(shape, dtype=np.float32), 0, -1) + np.asarray(grid.affine)[:3, 3]
    geo = TigreTool.build_tigre_geometry(shape, (1., 1., 1.), n_detector=(18, 48),
                                        d_detector=(1.25, 1.25), dso=100., dsd=150.)
    seconds = np.linspace(0., 10., view_count)
    angles = np.deg2rad(np.linspace(0., 300., view_count))
    views = ViewTable(range(view_count), seconds, angles, time_source="simulation_clock")
    scan = ShortScan.centered_cone(geo.sDetector[1], geo.DSD)
    gate_times = 4.35 + np.arange(len(TARGET_PHASES)) * 1.25 / len(TARGET_PHASES)
    gates = {phase: [Gate(float(t), 4)] for phase, t in zip(TARGET_PHASES, gate_times)}
    windows = select_windows(views, scan, TARGET_PHASES, gates)
    if any(w.status != "ok" for w in windows):
        raise RuntimeError("Engineering phantom has incomplete windows")
    # Circular distance on an explicitly defined ten-phase simulation clock.
    phase_diff = (seconds[:, None] - gate_times[None, :] + .625) % 1.25 - .625
    labels = np.argmin(np.abs(phase_diff), axis=1) + 1
    backend = TigreFDK(geo)
    parent = load_parent(checkpoint, device=device) if checkpoint else None
    calibration = Calibration()
    profiles = {}
    evidence = {"views": view_count, "shape": shape, "grid": asdict(grid), "motion_units": "mm",
                "angle_span_deg": 300., "duration_seconds": 10., "detector_shape": geo.nDetector.tolist(),
                "target_protocol": asdict(scan), "sample_seed": None, "parent": (
                    None if parent is None else {"sha256": parent.provenance["sha256"],
                                                 "run_id": parent.provenance["run_id"],
                                                 "normalization": parent.normalization,
                                                 "fusion": parent.provenance["pida_da"]["fusion"]}
                ), "conditions": {}}
    azimuth = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    normals = np.stack((np.zeros(len(azimuth)), np.sin(azimuth), np.cos(azimuth)), axis=1)

    for name, amplitude, period in (("static", 0., 1.25), ("slow", 2., 8.), ("fast", 3., 1.25)):
        def location(t):
            angle = 2 * np.pi * t / period
            return np.array([0., .25 * amplitude * np.cos(angle), amplitude * np.sin(angle)])

        def render(t):
            radial = np.linalg.norm(phantom_voxels - location(t), axis=-1)
            chamber = np.clip(4.5 - radial + .5, 0, 1)
            wall = np.clip(8. - radial + .5, 0, 1)
            return np.asarray(.026 * chamber + .021 * wall, dtype=np.float32)

        projections = np.stack([tigre.Ax(render(t), geo, np.asarray([a], dtype=np.float32),
                                         projection_type="Siddon")[0] for t, a in zip(seconds, angles)])
        preparer = ContributionPreparer(projections, views, grid, backend, "mu")
        raw = torch.from_numpy(preparer.full_fdk)
        by_view = {i: preparer.full_view(i) for i in {i for window in windows for i in window.indices}}
        directory = output / name
        if save_caches:
            directory.mkdir(exist_ok=False)
        statics, centered, per_view, sparse, refs, rois, points, identities = [], [], [], [], [], [], [], []
        audits = []
        for phase, window in zip(TARGET_PHASES, windows):
            t = window.target_seconds
            prepared = preparer.prepare_target(window, audit=True)
            groups_at = (np.asarray(window.edges_seconds[:-1]) + window.edges_seconds[1:]) / 2

            def field(at):
                shift = torch.tensor(location(at) - location(t), dtype=raw.dtype)
                return PullField(shift[:, None, None, None].expand(3, *shape), grid)

            static = calibration(raw).numpy()
            m12, _ = compose_prior(raw, prepared.full_contributions, list(map(field, groups_at)), grid, calibration)
            mv, _ = compose_prior(raw, [by_view[i] for i in window.indices],
                                  [field(seconds[i]) for i in window.indices], grid, calibration)
            identity, _ = compose_prior(raw, prepared.full_contributions, [field(t)] * 12, grid, calibration)
            identities.append(identity)
            if save_caches:
                phase_directory = directory / f"phase_{phase:02d}"
                phase_directory.mkdir()
                for key in ("short_fdk", "short_contributions", "full_contributions"):
                    np.save(phase_directory / f"{key}.npy", getattr(prepared, key))
            use = labels == phase
            sparse.append(backend.direct(projections[use], angles[use], short=False))
            statics.append(static)
            centered.append(m12.numpy())
            per_view.append(mv.numpy())
            refs.append(render(t))
            rois.append(np.linalg.norm(phantom_voxels - location(t), axis=-1) <= 7.)
            points.append(location(t) + 4.5 * normals)
            audits.append({"phase": phase, "window_ms": window.duration_seconds * 1000 / 12,
                           "coverage": window.view_fraction, "short_sum": asdict(prepared.short_error),
                           "full_sum": asdict(prepared.full_error),
                           "identity": asdict(sum_error(static, identity.numpy())),
                           "center_error_ms": window.center_error_seconds * 1000})
            profiles[f"{name}_phase{phase}_short_error"] = prepared.short_error_map
            profiles[f"{name}_phase{phase}_full_error"] = prepared.full_error_map
        sequences = dict(static=np.stack(statics), known_12=np.stack(centered), known_per_view=np.stack(per_view))
        if save_caches:
            np.save(directory / "full_fdk.npy", preparer.full_fdk)
            np.save(directory / "sparse_fdk.npy", np.stack(sparse))
            np.save(directory / "target.npy", np.stack(refs))
            np.save(directory / "roi.npy", np.stack(rois))
            _json(directory / "cache.json", {"schema_version": 1, "case_id": name, "animal_id": name,
                                            "phases": TARGET_PHASES, "grid": asdict(grid),
                                            "calibration": asdict(calibration),
                                            "intensity_domain": "mu",
                                            "origin": "engineering_phantom"})
        comparison = {}
        for key, values in sequences.items():
            metrics, outputs = {}, {"prior": values}
            if parent is not None:
                for switches in (Ablation(), Ablation(True, False), Ablation(False, True)):
                    parent.ablation = switches
                    out = predict_host(parent, torch.tensor(np.asarray(sparse)[None]), torch.tensor(values[None]))
                    outputs[switches.group] = out[0, 0].numpy()
                parent.ablation = Ablation()
            for route, series in outputs.items():
                metrics[route] = []
                for phase, image, ref, roi, wall in zip(TARGET_PHASES, series, refs, rois, points):
                    stats, trace = phase_metrics(image, ref, roi, grid, wall, normals, ProfileSpec(2.5, 31))
                    stats["phase"] = phase
                    metrics[route].append(stats)
                    distances, pred, truth, valid = trace
                    prefix = f"{name}_{key}_{route}_phase{phase}"
                    profiles[prefix] = pred
                    profiles[prefix + "_reference"] = truth
                    profiles[prefix + "_measurable"] = valid
                    profiles["distances_mm"] = distances
            comparison[key] = metrics
        routing = {}
        if parent is not None:
            case = SimpleNamespace(calibration=calibration, full_fdk=preparer.full_fdk, sparse_fdk=np.stack(sparse))
            for route, values in diagnostic_routes(parent, case, torch.from_numpy(sequences["known_12"])).items():
                routing[route] = [phase_metrics(image.numpy(), ref, roi, grid, wall, normals, ProfileSpec(2.5, 31))[0]
                                  for image, ref, roi, wall in zip(values, refs, rois, points)]
            original = predict_host(parent, torch.from_numpy(case.sparse_fdk[None]), raw[None])
            restored = predict_host(parent, torch.from_numpy(case.sparse_fdk[None]),
                                    torch.stack(identities)[None])
            identity_error = asdict(sum_error(original[0, 0].numpy(), restored[0, 0].numpy()))
        else:
            identity_error = None
        evidence["conditions"][name] = {"amplitude_mm": amplitude, "period_seconds": period,
                                        "audit": audits, "comparison": comparison, "pida_routes": routing,
                                        "host_identity_error": identity_error}
        print(f"{name}: {perf_counter() - start:.1f} seconds", flush=True)
    evidence["seconds"] = perf_counter() - start
    evidence["peak_gpu_bytes"] = (torch.cuda.max_memory_allocated(device)
                                  if torch.device(device).type == "cuda" else None)
    (output / "known_motion.json").write_text(json.dumps(evidence, indent=2, allow_nan=False), encoding="utf-8")
    np.savez_compressed(output / "known_motion_profiles.npz", **profiles)


def main():
    parser = argparse.ArgumentParser(description="TIGRE known-motion engineering phantom")
    parser.add_argument("--output", required=True)
    parser.add_argument("--parent")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--views", type=int, default=600)
    parser.add_argument("--save-caches", action="store_true")
    args = parser.parse_args()
    run(args.output, args.parent, device=args.device, view_count=args.views, save_caches=args.save_caches)


if __name__ == "__main__":
    main()
