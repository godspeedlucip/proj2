"""Wang Eqs. 5–8 and 11 for one example and a caller-supplied schedule."""

from collections.abc import Callable

from torch import Tensor


def _coefficients(alphas: Tensor, t: int) -> tuple[Tensor, Tensor, Tensor]:
    if alphas.ndim != 1 or not isinstance(t, int) or not 1 <= t <= len(alphas):
        raise ValueError("t must index the supplied 1-D alphas starting at 1")
    if not ((alphas[:t] >= 0) & (alphas[:t] <= 1)).all():
        raise ValueError("alphas must lie in [0, 1]")
    alpha = alphas[t - 1]
    previous = alphas[:t - 1].prod()  # Empty product gives gamma_0 = 1.
    return alpha, previous, previous * alpha


def noisy(y0: Tensor, eps: Tensor, alphas: Tensor, t: int) -> Tensor:
    if y0.shape != eps.shape:
        raise ValueError("noise must match y0")
    _, _, gamma = _coefficients(alphas, t)
    return gamma.sqrt() * y0 + (1 - gamma).sqrt() * eps


def posterior(y0: Tensor, yt: Tensor, alphas: Tensor, t: int) -> tuple[Tensor, Tensor]:
    """Return the posterior mean and scalar variance of y_(t-1)."""
    if y0.shape != yt.shape:
        raise ValueError("yt must match y0")
    alpha, previous, gamma = _coefficients(alphas, t)
    if gamma == 1:
        raise ValueError("posterior equations are undefined for gamma_t = 1")
    mean = (previous.sqrt() * (1 - alpha) * y0
            + alpha.sqrt() * (1 - previous) * yt) / (1 - gamma)
    variance = (1 - previous) * (1 - alpha) / (1 - gamma)
    return mean, variance


def noise_loss(
    predict: Callable[[Tensor, Tensor, int], Tensor],
    yt: Tensor, x: Tensor, t: int, eps: Tensor, weight: float | Tensor,
) -> Tensor:
    if t < 1 or x.shape != yt.shape or eps.shape != yt.shape:
        raise ValueError("expected t >= 1 and matching yt, x and eps shapes")
    prediction = predict(yt, x, t)
    if prediction.shape != eps.shape:
        raise ValueError("predicted noise must match eps")
    return weight * (prediction - eps).square().sum()
