import numpy as np
import torch

from rstar_marvel.bridge import Grid, PullField, compose_prior
from rstar_marvel.case import Gate, ViewTable
from rstar_marvel.prepare import Calibration, ContributionPreparer
from rstar_marvel.windows import ShortScan, select_windows


class LinearBackend:
    name = "test_linear"

    def __init__(self):
        self.calls = []

    def preprocess(self, projections, angles, *, short):
        self.calls.append(short)
        return projections * (np.arange(len(angles))[:, None, None] + 1) * (3 if short else 1)

    def backproject(self, weighted, indices):
        return weighted[indices].sum(0, keepdims=True)

    def direct(self, projections, angles, *, short):
        weights = (np.arange(len(angles)) + 1) * (3 if short else 1)
        return np.einsum("i,ijk->jk", weights, projections)[None]


def test_contributions_use_fixed_weights_and_calibrate_after_the_sum():
    seconds = np.linspace(0., 10., 121)
    views = ViewTable(range(len(seconds)), seconds, .55 * seconds)
    windows = select_windows(views, ShortScan(3.5, "test"), (1, 2), {1: [Gate(4.8)], 2: [Gate(5.2)]})
    projections = np.random.default_rng(4).normal(size=(len(seconds), 2, 3))
    backend = LinearBackend()
    grid = Grid.diagonal((1, 2, 3), (1., 1., 1.))
    case = ContributionPreparer(projections, views, grid, backend, "raw_test")
    for window in windows:
        target = case.prepare_target(window, audit=True)
        assert target.short_error.relative_l2 < 1e-12
        assert target.full_error.relative_l2 < 1e-12
        field = PullField(torch.zeros(3, *grid.shape, dtype=torch.float64), grid)
        raw = torch.from_numpy(case.full_fdk)
        prior, _ = compose_prior(raw, torch.from_numpy(target.full_contributions), [field] * 12, grid,
                                 Calibration((.05, 2., 0.)))
        torch.testing.assert_close(prior, .05 * raw.square() + 2 * raw)
    assert backend.calls == [False, True, True]
