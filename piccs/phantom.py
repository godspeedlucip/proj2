"""Small reproducible moving-sphere cone-beam simulation."""
from pathlib import Path

import numpy as np

from .cases import grid
from .io import load_json, save_json, temporary
from .operators import TigreOperators
from .solver import SolverConfig, residual, sart_sweep


def phantom_case():
    g = grid([24] * 3, [1.] * 3, [0.] * 3)
    rows = [dict(view_id=i, phase=i % 3 + 1, phase_source="synthetic_known_motion",
                 angle_deg=i*10., angle_rad=float(np.deg2rad(i*10.)), dso=80., dsd=120.,
                 offset_vu=[0., 0.], detector_rotation=[0.] * 3) for i in range(36)]
    return dict(kind="phantom", key="phantom/moving_ball", shape=[36, 48, 48],
                detector_spacing=[1., 1.], rows=rows, phases=[1, 2, 3],
                fit_grid=g, output_grid=g, domain="line_integral",
                mapping_is_simulation_assumption=False, baseline={},
                fdk=dict(filter="hann", dowang=False, padding=[0, 0]))


def components():
    z, y, x = np.ogrid[-11.5:12:1., -11.5:12:1., -11.5:12:1.]
    background = ((z+5)**2 + (y+4)**2 + (x-1)**2 <= 3.3**2).astype("float32") * .012
    moving = [(((z-4)**2 + (y-3)**2 + (x-center)**2 <= 2.7**2).astype("float32") * .045)
              for center in (-5., 0., 5.)]
    return background, moving


def generate_phantom(out):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    case = phantom_case()
    ops = TigreOperators(case, case["fit_grid"])
    background, moving = components()
    rays = np.empty(case["shape"], np.float32)
    for i, ball in enumerate(moving):
        ids = list(range(i, len(rays), 3))
        rays[ids] = ops.forward(background + ball, ids)
    with temporary(out / "projections.npy") as scratch:
        np.save(scratch, rays, allow_pickle=False)
    save_json(out / "phantom.json", case)
    return out


def read_case(root):
    case = load_json(root / "phantom.json")
    case.update(measurement=str(root / "projections.npy"), provenance_paths=[root / "phantom.json"])
    return case


def diagnose_phantom(out):
    from .fdk import fdk_rays
    from .solver import solve_phase

    root = generate_phantom(out)
    case = read_case(root)
    ops = TigreOperators(case, case["fit_grid"])
    background, moving = components()
    ids = list(range(36))
    static_y = ops.forward(background, ids)
    static = fdk_rays(case, ids, case["fit_grid"], static_y)
    static_peak = (np.asarray(np.unravel_index(np.argmax(static), static.shape)) - 11.5).tolist()
    xs = np.arange(24) - 11.5
    measured = np.load(root / "projections.npy")
    prior = fdk_rays(case, ids, case["fit_grid"], measured)
    centers, adjoint, updates = [], [], []
    for i, ball in enumerate(moving):
        phase_ids = ids[i::3]
        x, h = solve_phase(measured[phase_ids], phase_ids, ops, prior, (1., 1., 1.),
                           SolverConfig(max_outer=2, tv_backend="numpy"))
        signal = np.maximum(x[13:19, 12:18, :] - .01, 0).sum(axis=(0, 1))
        centers.append(float((signal * xs).sum() / signal.sum()) if signal.sum() else None)
    rng = np.random.default_rng(258)
    volume = rng.uniform(.1, 1., size=case["fit_grid"]["shape"]).astype(np.float32)
    for j in (0, 4, 9, 15, 24, 30):
        a = ops.forward(volume, [j])
        u = rng.uniform(.3, 1., size=a.shape).astype(np.float32)
        lhs, rhs = float(np.sum(a*u, dtype=np.float64)), float(np.sum(
            volume*ops.backproject(u, [j]), dtype=np.float64))
        adjoint.append(dict(view_id=j, relative=abs(lhs-rhs)/max(abs(lhs), abs(rhs), 1e-12)))
        controlled = ops.forward(np.ones_like(volume)*.02, [j])
        initial = np.zeros_like(volume)
        one = sart_sweep(initial, controlled, ops, [j], 1.)
        updates.append(dict(view_id=j, before=residual(ops.forward(initial,[j]), controlled)["relative"],
                            after=residual(ops.forward(one,[j]), controlled)["relative"]))
    result = dict(static_expected_zyx=[-5., -4., 1.], static_peak_zyx=static_peak,
                  expected_centers_x_mm=[-5., 0., 5.], recovered_centers_x_mm=centers,
                  relative_dot_errors=adjoint, controlled_updates=updates)
    result["passed"] = (np.linalg.norm(np.asarray(static_peak)-[-5.,-4.,1.]) <= 4.
                        and all(c is not None for c in centers)
                        and centers[0] < centers[1] < centers[2]
                        and centers[0] < 0 < centers[2]
                        and all(r["relative"] < .15 for r in adjoint)
                        and all(r["after"] < r["before"] for r in updates))
    save_json(root / "diagnostics.json", result)
    return result
