"""Full-volume SPM inference using the Junyun sliding-window protocol."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .marvel import ImageMarvel
from .model import Study
from .refiners.observed_image_filter import apply_multiscale_edge_filter
from .tiles import TILE, tiled_host

SCALE = 0.02


@torch.no_grad()
def reconstruct(model, cbct, prior, spacing, *, tile=TILE, edge_filter=False):
    """Return ten float32 TZYX phases in mm^-1. Spacing is in ZYX millimeters."""
    if model.job != "SPM":
        raise ValueError("Full reconstruction needs an SPM checkpoint")
    if cbct.ndim != 4 or cbct.shape[0] != 10 or prior.shape != cbct.shape[1:]:
        raise ValueError("Expected ten TZYX phases and a ZYX static prior")
    if min(prior.shape) < 9:
        raise ValueError("The coarse MARVEL grid needs at least three samples per axis")
    if len(spacing) != 3 or not all(np.isfinite(s) and s > 0 for s in spacing):
        raise ValueError("Expected positive ZYX spacing in millimeters")
    if not np.isfinite(cbct).all() or not np.isfinite(prior).all():
        raise ValueError("Non-finite CBCT or prior")
    device = next(model.parameters()).device
    f = torch.as_tensor(np.asarray(cbct, dtype=np.float32) / SCALE, device=device)
    p = torch.as_tensor(np.asarray(prior, dtype=np.float32) / SCALE, device=device)
    pitch = torch.as_tensor(spacing, dtype=torch.float32, device=device)
    # The patch trainer runs all phases at once. The full-volume evaluator
    # reuses the same six networks in groups of five target phases.
    model.eval()
    head = ImageMarvel(model.marvel.cfg, target_batch=5)
    head.load_state_dict(model.marvel.state_dict(), strict=True)
    head.requires_grad_(False).eval().to(device)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        parent = tiled_host(model.host, f, p, tuple(tile), tuple(k // 2 for k in tile), recompute=False)
        result = head(parent, f, p, pitch, shift_tta=True)
    raw = result.float().mul_(SCALE).cpu().numpy()
    if not np.isfinite(raw).all():
        raise FloatingPointError("Non-finite reconstruction")
    if edge_filter:
        spec = head.cfg["edge_filter"]
        return apply_multiscale_edge_filter(
            raw, spec["weights"], radii=tuple(spec["radii"]), device=device
        )
    return raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("cbct", type=Path, help="Ten-phase TZYX .npy in mm^-1")
    parser.add_argument("prior", type=Path, help="Static ZYX .npy in mm^-1")
    parser.add_argument("output", type=Path, help="New TZYX .npy in mm^-1")
    parser.add_argument("--spacing", nargs=3, type=float, required=True, metavar=("Z", "Y", "X"))
    parser.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
    parser.add_argument("--tile", nargs=3, type=int, default=TILE, metavar=("Z", "Y", "X"))
    parser.add_argument("--edge-filter", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output file already exists")
    net = Study.restore(args.checkpoint).to(args.device)
    result = reconstruct(
        net,
        np.load(args.cbct, allow_pickle=False),
        np.load(args.prior, allow_pickle=False),
        args.spacing,
        tile=args.tile,
        edge_filter=args.edge_filter,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        np.save(stream, result, allow_pickle=False)


if __name__ == "__main__":
    main()
