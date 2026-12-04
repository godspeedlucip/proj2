import pytest
import torch


def batch_for_loss():
    from marvel.contracts import Batch, SampleMeta
    target = torch.zeros(1, 1, 2, 2, 2)
    mask = target.clone(); mask.flatten()[:2] = 1
    return Batch(target, target, target, mask, torch.ones_like(target), [SampleMeta("loss", "one")])


def test_exact_loss_reduction_and_empty_masks():
    from marvel.config import LossConfig
    from marvel.losses.objective import compute_loss
    from marvel.evaluation.diagnostics import image_metrics
    b = batch_for_loss(); v = torch.zeros(1, 1, 3, 2, 2, 2, requires_grad=True)
    losses = compute_loss(b.target+2, v, b, LossConfig(), stage=2)
    assert losses['image_l1'].item() == 2
    assert losses['roi_l1'].item() == 0.5
    assert losses['smoothness'].item() == 0
    assert losses['total'].item() == pytest.approx(2.005)
    b.coronary_mask.zero_()
    assert compute_loss(b.target+2, v, b, LossConfig(), stage=2)['roi_l1'] == 0
    assert image_metrics(b.target+2, b)['roi_mae'] is None
    b.valid_mask.zero_()
    with pytest.raises(ValueError, match="valid"): compute_loss(b.target, v, b, LossConfig(), stage=2)


def test_stage1_smoothness_and_scale():
    from marvel.config import LossConfig
    from marvel.losses.objective import compute_loss
    b = batch_for_loss()
    v = torch.zeros(1, 1, 3, 2, 2, 2); v[..., 1, :, :] = 1
    assert compute_loss(b.target+2, v, b, LossConfig(intensity_scale=2), stage=1)['image_l1'] == 1
    assert compute_loss(b.target, v, b, LossConfig(), stage=1)['smoothness'] == 0
    assert compute_loss(b.target, v, b, LossConfig(), stage=2)['smoothness'] == 1


def test_jacobian_identity_and_fold():
    from marvel.evaluation.diagnostics import motion_diagnostics
    u = torch.zeros(1, 1, 3, 3, 4, 5)
    assert motion_diagnostics(u, stage=2)['nonpositive_jacobian_fraction'] == 0
    u[:, :, 0] = -2*torch.arange(5)
    assert motion_diagnostics(u, stage=2)['nonpositive_jacobian_fraction'] == 1
    assert motion_diagnostics(u[:, :, :, :1], stage=1)['nonpositive_jacobian_fraction'] == 1


def test_spherical_roi():
    from marvel.losses.objective import dilate_coronary_mask
    m = torch.zeros(1, 1, 11, 11, 11); m[0, 0, 5, 5, 5] = 1
    d = dilate_coronary_mask(m)
    assert d[0, 0, 5, 5, 9] == 1
    assert d[0, 0, 5, 6, 9] == 0
