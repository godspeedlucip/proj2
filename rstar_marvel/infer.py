from __future__ import annotations

from time import perf_counter

import torch

from .bridge import compose_prior
from .host import predict_host
from .prepare import sum_error
from .windows import TARGET_PHASES


def _device(adapter):
    return next(adapter.parameters()).device


def compose_case(adapter, case, *, training=False):
    """Process one MARVEL target at a time, preserving the separate ten-phase host axis."""
    device = _device(adapter)
    raw = torch.as_tensor(case.full_fdk, dtype=torch.float32, device=device)
    prior, support, velocities = [], [], []
    for phase in getattr(case, "phases", TARGET_PHASES):
        short_fdk, spar, contributions = case.target(phase)
        fields, velocity = adapter.fields(torch.as_tensor(short_fdk, dtype=raw.dtype, device=device),
                                         torch.as_tensor(spar, dtype=raw.dtype, device=device), case.grid)
        compensated, valid = compose_prior(raw, contributions, fields, case.grid, case.calibration)
        prior.append(compensated if training else compensated.cpu())
        support.append(valid if training else valid.cpu())
        if training and velocity is not None:
            velocities.append(velocity)
    return torch.stack(prior), torch.stack(support), velocities


@torch.no_grad()
def infer_case(parent, case, adapter=None, *, tile=None, overlap=(0, 0, 0), amp=False, reference=None):
    start = perf_counter()
    if parent.provenance.get("intensity_domain") not in (None, case.metadata["intensity_domain"]):
        raise ValueError("Cached calibrated domain differs from the parent checkpoint")
    if adapter is not None:
        adapter.eval()
    device = _device(adapter if adapter is not None else parent)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    static = torch.as_tensor(case.calibration(case.full_fdk), dtype=torch.float32)
    prior, support = (static, None) if adapter is None else compose_case(adapter, case)[:2]
    if reference == "static":
        reference = static[None]
    elif reference is not None:
        raise ValueError("Reference option must be static or absent")
    cbct = torch.as_tensor(case.sparse_fdk, dtype=torch.float32)
    output = predict_host(parent, cbct[None], prior[None], reference=reference, tile=tile,
                          overlap=overlap, amp=amp)
    report = {"seconds": perf_counter() - start, "device": str(device), "group": parent.ablation.group,
              "parent_sha256": parent.provenance.get("sha256"), "tile_zyx": tile,
              "overlap_zyx": overlap, "amp": amp,
              "peak_torch_cuda_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None}
    return output[0, 0], prior, support, report


@torch.no_grad()
def diagnostic_routes(parent, case, dynamic, **tiling):
    if parent.ablation.group != "G1":
        raise ValueError("Reference diagnostics require G1")
    static = torch.as_tensor(case.calibration(case.full_fdk), dtype=torch.float32)[None]
    dynamic = dynamic[None]
    cbct = torch.as_tensor(case.sparse_fdk, dtype=torch.float32)[None]
    a = predict_host(parent, cbct, static, **tiling)
    b = predict_host(parent, cbct, dynamic, **tiling)
    for values, native in ((static, a), (dynamic, b)):
        explicit = predict_host(parent, cbct, values, reference=values, **tiling)
        torch.testing.assert_close(native, explicit, rtol=1e-5, atol=1e-6)
    c = predict_host(parent, cbct, dynamic, reference=static, **tiling)
    d = predict_host(parent, cbct, static, reference=dynamic, **tiling)
    return {key: prediction[0, 0] for key, prediction in zip("ABCD", (a, b, c, d))}


def verify_tiling(parent, cbct, prior, tile, overlap):
    full = predict_host(parent, cbct, prior)
    tiled = predict_host(parent, cbct, prior, tile=tile, overlap=overlap)
    errors = (full - tiled).abs()
    from rstar4d.inference.sliding_window import starts

    partitions = []
    seams = torch.zeros(errors.shape[-3:], dtype=torch.bool, device=errors.device)
    for axis, (n, width, shared, alignment) in enumerate(zip(errors.shape[-3:], tile, overlap, (2, 8, 8))):
        edges = starts(n, width, shared, alignment)[1:]
        partitions.append(edges)
        for edge in edges:
            slices = [slice(None)] * 3
            slices[axis] = slice(max(0, edge - 1), min(edge + 2, n))
            seams[tuple(slices)] = True
    return {"volume": sum_error(full.cpu(), tiled.cpu()).__dict__, "partition_starts": partitions,
            "seam_max": float(errors[..., seams].max()) if seams.any() else None,
            "interior_max": float(errors[..., ~seams].max()) if not seams.all() else None}
