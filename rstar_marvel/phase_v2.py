"""Phase-labelled MARVEL primitives, independent of the legacy 12-window adapter."""
from __future__ import annotations

import numpy as np
import torch

from .bridge import Grid, PullField, indices


def phase_partition(view_labels, phases, *, subset=None):
    """Partition acquisition indices by actual phase. Missing groups are allowed only in a subset.

    An explicit subset (e.g., one short scan) returns empty groups for absent phases.
    Full-scan groups must match the declared phases exactly and exhaust all views.
    """
    labels = np.asarray(view_labels)
    phases = tuple(phases)
    if labels.ndim != 1 or not np.issubdtype(labels.dtype, np.integer) or not len(labels):
        raise ValueError("Expected a nonempty integer label per acquired view")
    if not phases or len(set(phases)) != len(phases) or set(np.unique(labels)) != set(phases):
        raise ValueError("Declared phase IDs must match the actual acquisition labels")
    if subset is None:
        chosen = np.arange(len(labels), dtype=np.int64)
    else:
        chosen = np.asarray(subset)
        if (chosen.ndim != 1 or not np.issubdtype(chosen.dtype, np.integer)
                or not len(chosen) or np.any(chosen < 0) or np.any(chosen >= len(labels))
                or len(np.unique(chosen)) != len(chosen)):
            raise ValueError("Invalid or duplicate acquisition indices")
        chosen = np.sort(chosen)
    return tuple(chosen[labels[chosen] == phase] for phase in phases)


def contributions_by_phase(backend, weighted, view_labels, phases, *, subset=None):
    """Backproject labelled subsets of an already weighted whole-scan projection stack."""
    groups = phase_partition(view_labels, phases, subset=subset)
    return np.stack([backend.backproject(weighted, group) for group in groups])


def safe_prior_fixed_roi(dynamic, static, support, roi):
    """Use a fixed ROI with the same static fallback at training and inference."""
    if dynamic.shape != static.shape or dynamic.shape != support.shape or dynamic.shape != roi.shape:
        raise ValueError("Dynamic, static, support and fixed ROI shapes must agree")
    support, roi = support.bool(), roi.bool()
    if not bool(roi.any()):
        raise ValueError("Fixed ROI is empty")
    return torch.where(support, dynamic, static), roi


def boundary_penalty(field: PullField, source_grid: Grid, roi: torch.Tensor) -> torch.Tensor:
    """Differentiable physical squared overflow of target-to-source sampling coordinates.

    The ROI lives on the field grid. The source grid may include a larger halo.
    """
    delta = field.displacement_mm
    if tuple(roi.shape) != field.grid.shape or not bool(roi.any()):
        raise ValueError("ROI must be nonempty and match the target field grid")
    voxel = indices(field.grid, delta)
    a = delta.new_tensor(np.asarray(field.grid.affine))
    inverse = delta.new_tensor(np.linalg.inv(np.asarray(source_grid.affine)))
    physical = voxel @ a[:3,:3].T + a[:3,3] + delta.movedim(0,-1)
    points = physical @ inverse[:3,:3].T + inverse[:3,3]
    upper = points.new_tensor(source_grid.shape)-1
    # Distances in millimeters along the grid axes, with tolerance for FP roundoff.
    outside = torch.relu(-points-1e-5) + torch.relu(points-upper-1e-5)
    spacing = torch.linalg.vector_norm(delta.new_tensor(source_grid.affine)[:3,:3],dim=0)
    return (outside*spacing).square().sum(-1)[roi.bool()].mean()
