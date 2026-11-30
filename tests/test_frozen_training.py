import numpy as np
import pytest
import torch

from rstar_marvel.checkpoint import load_motion, restore_motion, save_motion
from rstar_marvel.host import Ablation
from rstar_marvel.train import train_step


@pytest.mark.parametrize("flags", ((True, True), (True, False), (False, True)))
def test_final_loss_alone_updates_motion_and_keeps_parent_frozen(parent_factory, motion_factory, case, flags):
    parent = parent_factory(ablation=Ablation(*flags))
    motion = motion_factory()
    optimizer = torch.optim.Adam(motion.parameters(), lr=.02)
    parent.train()
    assert not parent.training
    target = np.repeat(case.full_fdk[None], 10, axis=0)
    roi = np.ones_like(target, dtype=bool)
    metrics = train_step(motion, parent, case, target, roi, optimizer, audit=True,
                         prior_weight=0., final_weight=1., smooth_weight=0., final_loss={"kind": "l1"})
    assert metrics["parent_state_unchanged"]
    assert metrics["parameters_with_gradients"] == metrics["updated_parameter_tensors"] == 1
    assert metrics["prior_mae_per_mm"] is None
    assert torch.isfinite(motion.network.shift.grad).all()


def test_prior_only_update_and_resume_restores_optimizer_rng_and_switches(tmp_path, parent_factory, motion_factory, case):
    parent = parent_factory("residual")
    motion = motion_factory()
    optimizer = torch.optim.Adam(motion.parameters(), lr=.02)
    target = np.repeat(case.full_fdk[None], 10, axis=0)
    roi = np.ones_like(target, dtype=bool)
    metrics = train_step(motion, parent, case, target, roi, optimizer, audit=True,
                         prior_weight=1., final_weight=0., smooth_weight=0., final_loss={"kind": "l1"})
    assert metrics["prior_mae_per_mm"] > 0.
    path = tmp_path / "state.pt"
    save_motion(path, motion, parent, optimizer, epoch=2, data_split={"train": ["a"]}, run_protocol={"seed": 1})
    expected_rng = torch.rand(3)
    new_motion = motion_factory()
    new_optimizer = torch.optim.Adam(new_motion.parameters(), lr=.1)
    state = load_motion(path)
    epoch = restore_motion(state, new_motion, parent, optimizer=new_optimizer,
                           data_split={"train": ["a"]}, run_protocol={"seed": 1})
    assert epoch == 2 and new_optimizer.param_groups[0]["lr"] == .02
    torch.testing.assert_close(new_motion.network.shift, motion.network.shift)
    torch.testing.assert_close(torch.rand(3), expected_rng)
    parent.ablation = Ablation(False, True)
    with pytest.raises(ValueError, match="ablation"):
        restore_motion(state, new_motion, parent)
