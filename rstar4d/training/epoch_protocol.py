from collections import defaultdict
from math import ceil
from statistics import mean, median

import numpy as np


def select_scans(records, fraction, epoch, seed, *, validation=False):
    records = sorted(records, key=lambda row: row['case_id'])
    count = ceil(fraction * len(records))
    cycle_size = ceil(len(records) / count)
    cycle, offset = divmod(epoch - 1, cycle_size)
    rng = np.random.default_rng([seed, int(validation), cycle if validation else epoch])
    order = rng.permutation(len(records))
    start = offset * count if validation else 0
    return [records[order[i % len(records)]] for i in range(start, start + count)], cycle_size


def validation_score(history, validation_ids):
    by_scan = defaultdict(list)
    for row in history:
        for case, loss in row['validation_cases'].items():
            by_scan[case].append(loss)
    if set(by_scan) != set(validation_ids):
        raise ValueError('Validation window is missing one or more scans')
    return mean(map(mean, by_scan.values()))


def check_convergence(history, validation_ids, cycle_size):
    epoch = history[-1]['epoch']
    window = ceil(12 / cycle_size) * cycle_size
    if epoch < max(36, 2 * window) or epoch % cycle_size or len(history) < 2 * window:
        return None

    earlier, current = history[-2 * window:-window], history[-window:]
    old_train = median(row['train_total'] for row in earlier)
    train = median(row['train_total'] for row in current)
    old_val = validation_score(earlier, validation_ids)
    val = validation_score(current, validation_ids)
    train_change = abs(train - old_train) / max(abs(old_train), 1e-8)
    val_change = abs(val - old_val) / max(abs(old_val), 1e-8)
    steady = train_change <= .02 and val_change <= .01
    previous = next((row['convergence'] for row in reversed(history[:-1]) if row.get('convergence')), {})
    return {'window_epochs': window, 'training_median': train, 'validation_scan_equal_l1': val,
            'training_relative_change': train_change, 'validation_relative_change': val_change,
            'steady': steady, 'converged': steady and previous.get('steady', False)}
