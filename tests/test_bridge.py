import pytest
import torch

from rstar_marvel.bridge import Grid, PullField, compose_prior, warp
from rstar_marvel.prepare import Calibration


@pytest.mark.parametrize("axis,spacing", [(0, 2.), (1, 3.), (2, 4.)])
def test_pull_direction_mm_axes_roi_and_bounds(axis, spacing):
    grid = Grid.diagonal((5, 5, 5), (2., 3., 4.), (10., -5., 30.))
    source = torch.zeros(grid.shape)
    source[2, 2, 2] = 1
    field = torch.zeros((3, *grid.shape))
    field[axis] = spacing
    result, supported = warp(source, grid, PullField(field, grid))
    location = [2, 2, 2]
    location[axis] -= 1
    assert result[tuple(location)] == 1
    assert torch.count_nonzero(result) == 1
    assert supported.sum() == 100


def test_disjoint_field_roi_and_calibration_order():
    grid = Grid.diagonal((4, 4, 4), (1., 1., 1.), (0., 0., 0.))
    roi = Grid.diagonal((2, 2, 2), (1., 1., 1.), (1., 1., 1.))
    raw = torch.arange(64, dtype=torch.float64).reshape(grid.shape)
    contribution = raw / 3
    identity = PullField(torch.zeros(3, *roi.shape, dtype=raw.dtype), roi)
    prior, valid = compose_prior(raw, [contribution], [identity], grid, Calibration((.1, 1., .2)))
    torch.testing.assert_close(prior, raw.square() * .1 + raw + .2)
    assert valid.sum() == 8 and not valid[0, 0, 0]


def test_zero_field_is_bitwise_identity_with_input_gradients():
    grid = Grid.diagonal((2, 24, 24), (1., 1., 1.))
    values = torch.rand(grid.shape, generator=torch.Generator().manual_seed(7))
    displacement = torch.zeros((3, *grid.shape), requires_grad=True)
    field = PullField(displacement, grid)
    result, _ = compose_prior(values, [values / 12] * 12, [field] * 12, grid, Calibration())
    assert torch.equal(values, result)
    result.sum().backward()
    assert torch.count_nonzero(displacement.grad) > 0
