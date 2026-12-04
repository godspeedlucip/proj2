import torch
import pytest


def model():
    from marvel.config import ModelConfig
    from marvel.models.mpnet import MPNet
    return MPNet(ModelConfig(k=4, channels=(2, 4, 4), profile='debug'))


def test_schedule_endpoints():
    from marvel.training.schedule import learning_rate_at
    assert learning_rate_at(0, 30) == 1e-4
    assert learning_rate_at(29, 30) == 1e-5
    assert learning_rate_at(0, 1) == 1e-4
    with pytest.raises(ValueError): learning_rate_at(30, 30)


def test_stage1_frozen_then_stage2_transfer():
    from marvel.training.stages import initialize_stage2, build_optimizer
    from marvel.config import TrainingConfig
    from marvel.models.blocks import AxisMix, SpatialMix
    m = model(); x = torch.randn(1, 2, 4, 1, 12, 12)
    before = {n:p.detach().clone() for n, p in m.named_parameters() if '.z.' in n}
    dz = m.head.weight[2::3].detach().clone()
    opt = build_optimizer(m, TrainingConfig())
    m(x).square().mean().backward(); opt.step()
    for n, p in m.named_parameters():
        if '.z.' in n:
            assert p.grad is None and torch.equal(p, before[n])
    assert torch.equal(m.head.weight[2::3], dz)
    expected = m(x).detach()
    target = model()
    report = initialize_stage2(target, m.state_dict())
    assert report['zeroed']
    target.downsample_z = False
    torch.testing.assert_close(target(x)[:, :, :2], expected[:, :, :2])
    assert not target(x)[:, :, 2].count_nonzero()
    assert all(p.requires_grad for n, p in target.named_parameters() if '.z.' in n)
    opt2 = build_optimizer(target, TrainingConfig(stage=2))
    assert not opt2.state
    target.downsample_z = True
    target(torch.randn(1, 2, 4, 3, 12, 12))[:, :, 2].sum().backward()
    assert target.head.weight.grad[2::3].abs().sum() > 0
    with pytest.raises(RuntimeError): initialize_stage2(target, {})
