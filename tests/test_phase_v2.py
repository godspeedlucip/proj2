import numpy as np
import pytest
import torch

from rstar_marvel.bridge import Grid, PullField, compose_prior
from rstar_marvel.prepare import Calibration
from rstar_marvel.phase_v2 import phase_partition, contributions_by_phase, safe_prior_fixed_roi, boundary_penalty

class Backend:
    def __init__(self):
        self.calls = []
    def backproject(self, weighted, indices):
        self.calls.append(tuple(indices))
        return weighted[indices].sum(axis=0)

def test_phase_partition_actual_labels_and_full_scan_weights():
    labels = np.array([1, 3, 2, 3, 2, 1, 3])
    groups = phase_partition(labels, (1, 2, 3))
    assert [g.tolist() for g in groups] == [[0,5],[2,4],[1,3,6]]
    weighted = np.arange(7*2*3*4, dtype=np.float32).reshape(7,2,3,4)
    backend = Backend()
    parts = contributions_by_phase(backend, weighted, labels, (1,2,3))
    np.testing.assert_array_equal(parts.sum(0), weighted.sum(0))
    assert backend.calls == [(0,5),(2,4),(1,3,6)]
    with pytest.raises(ValueError):
        phase_partition(labels, (1,2))
    with pytest.raises(ValueError):
        phase_partition(labels, (1,2,3,4))

@pytest.mark.parametrize('n', [10,11])
def test_zero_motion_preserves_static_with_actual_phase_count(n):
    grid = Grid.diagonal((2,3,4),(.375,.48,.48))
    parts = torch.randn(n,*grid.shape)
    raw = parts.sum(0)
    field = PullField(torch.zeros(3,*grid.shape),grid)
    calibration = Calibration((.2, .9, .003))
    prior,support = compose_prior(raw, parts, [field]*n, grid,calibration)
    torch.testing.assert_close(prior,calibration(raw),rtol=0,atol=0)
    assert support.all()

def test_fixed_roi_fallback_keeps_all_supervised_voxels_and_boundary_gradient():
    grid = Grid.diagonal((3,4,5),(.4,.6,.8))
    delta = torch.zeros(3,*grid.shape)
    delta[0] = 4.
    delta.requires_grad_()
    roi = torch.ones(grid.shape,dtype=torch.bool)
    support = torch.zeros_like(roi)
    raw = torch.ones(grid.shape)
    prior, valid = safe_prior_fixed_roi(raw*2,raw,support,roi)
    assert torch.equal(valid,roi)
    torch.testing.assert_close(prior,raw)
    penalty = boundary_penalty(PullField(delta,grid),grid,roi)
    assert penalty.item()>0
    penalty.backward()
    assert delta.grad[0].mean()>0
    zero=PullField(torch.zeros_like(delta),grid)
    assert boundary_penalty(zero,grid,roi).item()==0

def test_short_partition_can_omit_source_phase_but_not_duplicate_view():
    labels=np.array([1,2,3,1,3,2])
    groups=phase_partition(labels,(1,2,3),subset=[4,0,3])
    assert [g.tolist() for g in groups]==[[0,3],[],[4]]
    with pytest.raises(ValueError):
        phase_partition(labels,(1,2,3),subset=[0,0,1])
