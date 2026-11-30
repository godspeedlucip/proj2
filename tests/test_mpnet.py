import sys

import torch

from rstar_marvel.official import InputProtocol, independent_mpnet
from rstar_marvel.bridge import Grid


def test_independent_mpnet_runs_without_the_standalone_marvel_project(monkeypatch):
    monkeypatch.setitem(sys.modules, "marvel", None)
    grid = Grid.diagonal((3, 5, 7), (1.5, 1., .5))
    adapter = independent_mpnet({"k": 12, "channels": [4, 8], "profile": "debug"},
                               InputProtocol(.02, 12.))
    fdk = torch.full(grid.shape, .02)
    spar = fdk.expand(12, *grid.shape) / 12

    fields, velocity = adapter.fields(fdk, spar, grid)

    assert velocity.shape == (12, 3, *grid.shape)
    assert len(fields) == 12 and all(field.grid == grid for field in fields)
    loss = torch.stack([field.displacement_mm.square().mean() for field in fields]).sum()
    loss.backward()
    gradient = adapter.network.head.weight.grad
    assert torch.isfinite(gradient).all() and torch.count_nonzero(gradient) > 0
