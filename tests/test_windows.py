import numpy as np
import pytest

from rstar_marvel.case import Gate, ViewTable
from rstar_marvel.windows import ShortScan, select_windows


def table(times, angles, labels=None):
    return ViewTable([str(i) for i in range(len(times))], times, angles, labels)


def test_exact_gates_and_time_bins_with_nonuniform_sampling():
    duration = 10.
    times = duration * np.linspace(0, 1, 241)**1.1
    angles = .6 * times + .01 * times**2
    views = table(times, angles)
    protocol = ShortScan(3.5, "centered-cone")
    first, second, third = select_windows(
        views, protocol, (1, 2, 3), {1: [Gate(4.8, 2), Gate(5.2, 3)], 2: [Gate(.2)]}
    )
    assert first.target_seconds == 4.8 and first.heartbeat == 2
    assert first.angle_span_rad >= protocol.angle_span_rad
    assert first.view_fraction == len(first.indices) / len(times)
    np.testing.assert_array_equal(np.concatenate(first.groups), first.indices)
    np.testing.assert_allclose(np.diff(first.edges_seconds), first.duration_seconds / 12)
    assert len(set(map(len, first.groups))) > 1
    assert second.status == "insufficient_angular_coverage"
    assert third.status == "missing_phase"


def test_label_interval_midpoint_and_descending_angles():
    times = np.linspace(0, 10, 101)
    views = table(times, np.mod(5.9 - .6 * times, 2 * np.pi), np.where((times >= 4) & (times <= 5), 1, 2))
    result, = select_windows(views, ShortScan(3.5, "centered-cone"), (1,))
    assert result.target_seconds == 4.5
    assert result.time_source == "discrete_label_midpoint"


def test_empty_window_stays_ineligible():
    times = np.r_[np.linspace(0, 3, 40), np.linspace(7, 10, 40)]
    result, = select_windows(table(times, .6 * times), ShortScan(3.5, "centered-cone"), (1,), {1: [Gate(5.)]})
    assert result.status == "empty_subwindow"
    assert any(not len(group) for group in result.groups)
