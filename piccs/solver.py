"""Single-view SART followed by line-searched PICCS TV steps."""
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .tv import is_numpy, tv_value_grad


@dataclass(frozen=True)
class SolverConfig:
    alpha: float = 0.5
    relaxation: float = 1.0
    epsilon: float = 1e-6
    max_outer: int = 50
    tv_inner: int = 20
    rel_tol: float = 1e-4
    patience: int = 3
    fallback_relative_step: float = 1e-4
    max_backtracks: int = 24
    nonnegative: bool = False
    tv_backend: str = "cuda"
    tv_slab: int = 32

    def __post_init__(self):
        values = self.alpha, self.relaxation, self.epsilon, self.rel_tol, self.fallback_relative_step
        if (not np.isfinite(values).all() or not 0 <= self.alpha <= 1
                or min(values[1:]) <= 0 or self.tv_backend not in {"cuda", "numpy"}
                or any(type(n) != int or n < 1 for n in (
                    self.max_outer, self.tv_inner, self.patience, self.tv_slab))
                or type(self.max_backtracks) != int or self.max_backtracks < 0):
            raise ValueError("invalid solver configuration")


def _predict(ops, x, ids):
    f = getattr(ops, "fit_forward", ops.forward)
    return f(x, ids)


def _sqnorm(a, b=None):
    if a.ndim < 2:
        d = a.astype(np.float64) - b if b is not None else a.astype(np.float64)
        return float(np.sum(d*d))
    total = 0.
    for lo in range(0, len(a), 16):
        d = a[lo:lo+16].astype(np.float64)
        if b is not None:
            d -= b[lo:lo+16]
        total += np.sum(d*d)
    return float(total)


def residual(yp, y, mask=None):
    if mask is not None:
        yp, y = yp[mask], y[mask]
    numerator, denominator = _sqnorm(yp, y), _sqnorm(y)
    if not np.isfinite([numerator, denominator]).all():
        raise FloatingPointError("non-finite projection residual")
    return dict(sse=numerator, signal_sq=denominator,
                relative=float(np.sqrt(numerator / denominator)) if denominator else None,
                valid=int(y.size))


def sart_sweep(x, y, ops, ids, relaxation, *, row_lengths=None, valid=None, inplace=False):
    """Sequential single-angle normalized SART; no update at uncovered voxels."""
    ids = list(ids)
    if not inplace:
        x = x.copy()
    if row_lengths is None:
        row_lengths = _predict(ops, np.ones_like(x), ids)
    for i, view_id in enumerate(ids):
        rays = ops.forward(x, [view_id])
        row = row_lengths[i:i+1]
        covered = row > 0
        if valid is not None:
            covered &= valid[i:i+1]
        rays = np.subtract(y[i:i+1], rays)
        np.divide(rays, row, out=rays, where=covered)
        rays[~covered] = 0
        nr = ops.backproject(rays, [view_id])
        col_weights = np.ones_like(rays) if valid is None else valid[i:i+1].astype(rays.dtype)
        col = ops.backproject(col_weights, [view_id])
        # In-place block update avoids a volume-wide boolean buffer.
        quantum = 16 if x.ndim > 1 else len(x)
        for lo in range(0, len(x), quantum):
            sl = slice(lo, lo+quantum)
            c = col[sl]
            d = nr[sl]
            good = c > 0
            np.divide(d, c, out=d, where=good)
            d[~good] = 0
            if relaxation != 1.:
                d *= relaxation
            x[sl] += d
    return x


def piccs_value_grad(x, prior, spacing, epsilon, alpha, *, slab=None, gradient=True):
    value, grad = 0., None
    for factor, shift in ((1-alpha, None), (alpha, prior)):
        if not factor:
            continue
        v, g = tv_value_grad(x, spacing, epsilon, slab=slab, gradient=gradient, subtract=shift)
        value += factor * v
        if gradient:
            if factor != 1.:
                g *= factor
            if grad is None:
                grad = g
            else:
                grad += g
    return value, grad


def _grad_norm(grad):
    if is_numpy(grad):
        return np.sqrt(_sqnorm(grad))
    import torch
    return float(torch.linalg.vector_norm(grad))


def tv_descent(x, prior, spacing, config, base_step):
    """Return updated volume plus one line-search record per configured step."""
    history = []
    arg = (prior, spacing, config.epsilon, config.alpha)
    for j in range(config.tv_inner):
        before, g = piccs_value_grad(x, *arg, slab=config.tv_slab)
        norm = _grad_norm(g)
        if not np.isfinite([before, norm]).all():
            raise FloatingPointError(f"nonfinite TV objective/gradient at step {j+1}")
        step, after, trials = 0., before, 0
        status = "zero_gradient"
        if norm > 0 and base_step > 0:
            status = "no_descent"
            g /= norm
            for backtrack in range(config.max_backtracks + 1):
                candidate_step = base_step * (0.5 ** backtrack)
                if is_numpy(x):
                    candidate = x - candidate_step * g
                    if config.nonnegative:
                        np.maximum(candidate, 0, out=candidate)
                else:
                    candidate = x.add(g, alpha=-candidate_step)
                    if config.nonnegative:
                        candidate.clamp_min_(0)
                trial, _ = piccs_value_grad(candidate, *arg, slab=config.tv_slab, gradient=False)
                trials = backtrack
                if np.isfinite(trial) and trial <= before:
                    x, step, after, status = candidate, candidate_step, trial, "accepted"
                    break
            if not np.isfinite(trial):
                raise FloatingPointError(f"TV line search remained nonfinite at step {j+1}")
            del candidate
        history.append(dict(step_index=j+1, step=float(step), backtracks=trials,
                            objective_before=float(before), objective_after=float(after),
                            gradient_norm=float(norm), status=status))
    return x, history


def solve_phase(y, ids, ops, prior, spacing, config, *, valid=None, on_round=None,
                resume=None, on_checkpoint=None):
    """Independently initialize a phase, and return its fitted volume and history."""
    if not isinstance(config, SolverConfig):
        config = SolverConfig(**config)
    ids = list(ids)
    if not ids or len(set(ids)) != len(ids) or len(ids) != y.shape[0]:
        raise ValueError("solver needs unique fitting IDs aligned with measured rays")
    if valid is not None and valid.shape != y.shape:
        raise ValueError("ray mask shape differs from measurements")
    if not np.isfinite(prior).all() or not np.isfinite(y).all():
        raise FloatingPointError("nonfinite solver inputs")
    if valid is not None and valid.all():
        valid = None
    if resume is None:
        x, history, changes = prior.copy(), [], 0
    else:
        saved, history, changes = resume
        if (saved.shape != prior.shape or not np.isfinite(saved).all() or
                saved.dtype != prior.dtype or len(history) > config.max_outer or
                [r["outer"] for r in history] != list(range(1, len(history)+1)) or
                not 0 <= changes <= config.patience):
            raise ValueError("invalid solver checkpoint")
        x, history = saved.copy(), list(history)
    record = dict(iterations=history, termination="max_outer")
    if changes >= config.patience:
        record["termination"] = "relative_change"
        return x, record
    if len(history) == config.max_outer:
        return x, record
    rowstat = _predict(ops, np.ones_like(prior), ids)
    pnorm = np.sqrt(_sqnorm(prior))
    evaluate = lambda arr: residual(_predict(ops, arr, ids), y, valid)
    before = evaluate(x)
    if config.tv_backend == "cuda":
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("configured TV CUDA backend unavailable")
        source = prior if prior.flags.writeable else prior.copy()
        gpu_prior = torch.from_numpy(source).to("cuda")
        del source
    for outer in range(len(history), config.max_outer):
        start = perf_counter()
        previous = x.copy()
        sart_sweep(x, y, ops, ids, config.relaxation, row_lengths=rowstat, valid=valid, inplace=True)
        if config.nonnegative:
            np.maximum(x, 0, out=x)
        post_sart = evaluate(x)
        after_sart_time = perf_counter()
        dx = np.sqrt(_sqnorm(x, previous))
        length = dx if dx > 0 else config.fallback_relative_step * max(pnorm, 1e-12)
        if config.tv_backend == "cuda":
            tx, steps = tv_descent(torch.from_numpy(x).to("cuda"), gpu_prior, spacing,
                                   config, length / config.tv_inner)
            tvx = tv_value_grad(tx, spacing, config.epsilon, slab=config.tv_slab, gradient=False)[0]
            tvdiff = tv_value_grad(tx, spacing, config.epsilon, slab=config.tv_slab,
                                   gradient=False, subtract=gpu_prior)[0]
            x = tx.cpu().numpy()
            del tx
            # Return cached CUDA blocks before TIGRE's own allocator runs.
            torch.cuda.empty_cache()
        else:
            x, steps = tv_descent(x, prior, spacing, config, length / config.tv_inner)
            tvx = tv_value_grad(x, spacing, config.epsilon, slab=config.tv_slab, gradient=False)[0]
            tvdiff = tv_value_grad(x, spacing, config.epsilon, slab=config.tv_slab,
                                   gradient=False, subtract=prior)[0]
        after_tv_time = perf_counter()
        delta = np.sqrt(_sqnorm(x, previous)) / max(np.sqrt(_sqnorm(previous)), 1e-12)
        del previous
        after = evaluate(x)
        changes = changes + 1 if delta < config.rel_tol else 0
        entry = dict(outer=outer+1, residual_before=before, residual_after_sart=post_sart,
                     residual_after_tv=after, relative_change=float(delta),
                     sart_update_l2=float(dx), fallback_step=not dx, tv_x=tvx,
                     tv_x_minus_prior=tvdiff, tv_steps=steps, seconds=perf_counter()-start,
                     sart_and_residual_s=after_sart_time-start,
                     tv_and_transfer_s=after_tv_time-after_sart_time)
        record["iterations"].append(entry)
        if on_round:
            on_round(entry)
        if on_checkpoint:
            on_checkpoint(x, record["iterations"], changes)
        if changes >= config.patience:
            record["termination"] = "relative_change"
            break
        before = after
    return x, record
