"""Reproducible epoch sampling and nnU-Net-style polynomial LR decay."""
from __future__ import annotations

import math
import random
import statistics


def epoch_sample(rows, fraction, seed, epoch, split):
    if not rows or not 0 < fraction <= 1 or epoch < 1:
        raise ValueError('Require a nonempty pool, fraction in (0, 1], and positive epoch')
    # Split-specific seeds also make resumption independent of unrelated RNG calls.
    count = math.ceil(len(rows) * fraction)
    return random.Random(f'{seed}:{epoch}:{split}').sample(list(rows), count)


def poly_lr(initial_lr, current_epoch, max_epochs, exponent=.9):
    if not (math.isfinite(initial_lr) and initial_lr > 0 and 0 <= current_epoch <= max_epochs
            and max_epochs > 0 and math.isfinite(exponent) and exponent > 0):
        raise ValueError('Invalid polynomial learning-rate schedule')
    return initial_lr * (1 - current_epoch / max_epochs) ** exponent


def loss_converged(records, *, minimum=90, window=30, relative=.01):
    """Require both losses to stabilize across three adjacent moving-average windows."""
    if minimum < 1 or window < 1 or not (0 < relative < 1):
        raise ValueError('Invalid convergence criteria')
    if len(records) < max(minimum, 3 * window):
        return False
    recent = records[-3 * window:]
    for key in ('train_loss', 'validation_loss'):
        values = [r[key] for r in recent]
        if not all(math.isfinite(x) for x in values):
            return False
        means = [statistics.mean(values[i:i+window]) for i in range(0, 3*window, window)]
        if (max(means) - min(means)) / max(abs(statistics.mean(means)), 1e-12) > relative:
            return False
    return True
