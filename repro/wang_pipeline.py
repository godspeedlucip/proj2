"""Wang stage boundaries. Model sampling and the iteration schedule are external."""

from torch import Tensor

from .wang_inputs import check_slice, check_views


def enhance(x: Tensor, *, reverse) -> Tensor:
    """Run a verified conditional reverse process on one existing FDK slice."""
    check_slice(x, None)
    result = reverse(x)
    check_slice(result, None)
    return result


def _missing(record) -> bool:
    """Check phase bundles without iterating over tensor pixels or voxels."""
    if isinstance(record, Tensor):
        return record.numel() == 0
    if isinstance(record, (list, tuple)):
        return not record or any(_missing(item) for item in record)
    if isinstance(record, dict):
        return not record or any(_missing(item) for item in record.values())
    return record is None


def _group_sizes(groups, name: str) -> list[int]:
    if groups is None or len(groups) != 10:
        raise ValueError(f"{name} requires 10 phase groups")
    sizes = []
    for phase, group in enumerate(groups):
        if _missing(group) or len(group) == 0:
            raise ValueError(f"missing {name} at phase index {phase}")
        sizes.append(len(group))
    return sizes


def reconstruct(estimate: Tensor, projections, geometries, fields, *, solve) -> Tensor:
    """Validate one target's ordered inputs and call the supplied solver.

    Each phase has a projection group, matching geometry records and a warp
    bundle. The solver binds their operators to wang_moco.update and owns
    the verified iteration order, weights and relaxation schedule.
    """
    counts = _group_sizes(projections, "projections")
    records = _group_sizes(geometries, "geometries")
    check_views(list(zip(counts, records)))
    if fields is None or len(fields) != len(counts) or any(_missing(f) for f in fields):
        raise ValueError("fields must be available for each phase")
    if not isinstance(estimate, Tensor) or estimate.numel() == 0:
        raise ValueError("a nonempty target estimate is required")
    return solve(estimate, projections, geometries, fields)
