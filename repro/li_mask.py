"""Li's absorbing transition and single-time contribution to Eq. 8."""

import torch
from torch import Tensor
from torch.nn.functional import cross_entropy


def transition(n: int, m: int, beta: float) -> Tensor:
    """Return Eq. 6 with source states on rows. State m is included in n."""
    if not 0 <= m < n or not 0 <= beta <= 1:
        raise ValueError("expected a valid mask state and a probability in [0, 1]")
    matrix = torch.eye(n) * (1 - beta)
    matrix[:, m] += beta
    return matrix


def masked_loss(
    logits: Tensor, y0: Tensor, yt: Tensor, m: int, t: int, T: int,
) -> Tensor:
    """Sum over masked sites of one sample. The last logits axis indexes codes."""
    if not 1 <= t <= T:
        raise ValueError("training step must be in 1..T")
    if y0.shape != yt.shape or logits.shape[:-1] != y0.shape:
        raise ValueError("logits must have one class vector per code position")
    masked = yt == m
    nll = cross_entropy(logits[masked], y0[masked], reduction="sum")
    return (1 - (t - 1) / T) * nll
