"""A single phase subset of Wang's MC-OS-SART (Eq. 14)."""

from collections.abc import Callable

from torch import Tensor

Operator = Callable[[Tensor], Tensor]


def update(
    x: Tensor, p: Tensor, *,
    to_k: Operator, project: Operator, w: Operator,
    backproject: Operator, to_t: Operator, inv_v: Operator,
    relaxation: float,
) -> Tensor:
    """The two warps map images between phases and are supplied independently."""
    simulated = project(to_k(x))
    if simulated.shape != p.shape:
        raise ValueError("measured and simulated projections must have the same shape")
    residual = p - simulated
    correction_k = backproject(w(residual))
    correction_t = inv_v(to_t(correction_k))
    if correction_t.shape != x.shape:
        raise ValueError("correction must match the target estimate")
    return x + relaxation * correction_t
