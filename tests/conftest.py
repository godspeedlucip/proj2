from types import SimpleNamespace

import numpy as np
import pytest
import torch

from rstar4d.models.model import create_model
from rstar_marvel.bridge import Grid
from rstar_marvel.host import FrozenParent
from rstar_marvel.official import InputProtocol, MotionAdapter
from rstar_marvel.prepare import Calibration


@pytest.fixture(autouse=True, scope="session")
def threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def parent_factory():
    def make(fusion="concat", **kwargs):
        torch.manual_seed(81)
        model = create_model(2, stam={"mode": "joint"},
                             pida_da={"enabled": True, "train_policy": "pida_only" if fusion == "residual" else "stam"})
        return FrozenParent(model, {"offset": 0., "scale": .02}, provenance={"sha256": "fixture"}, **kwargs)
    return make


class UniformMotion(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.shift = torch.nn.Parameter(torch.tensor(.25))
        self.register_buffer("direction", torch.tensor([1., 0., 0.]).reshape(1, 1, 3, 1, 1, 1))

    def forward(self, values):
        field = self.shift * self.direction
        return field.expand(1, 12, 3, *values.shape[-3:])


@pytest.fixture
def motion_factory():
    return lambda: MotionAdapter(UniformMotion(), InputProtocol(.02, 12.), "test_fixture",
                                 field_kind="svf_xyz_voxels", integration_steps=1)


@pytest.fixture
def case():
    grid = Grid.diagonal((2, 9, 11), (1., 1., 1.))
    g = np.random.default_rng(21)
    static = g.uniform(.015, .035, grid.shape).astype("float32")
    sparse = g.uniform(.01, .04, (10, *grid.shape)).astype("float32")
    contributions = np.broadcast_to(static / 12, (12, *grid.shape)).copy()
    return SimpleNamespace(grid=grid, full_fdk=static, sparse_fdk=sparse, calibration=Calibration(),
                           metadata={"intensity_domain": "attenuation_mm^-1"},
                           target=lambda phase: (static, contributions, contributions))
