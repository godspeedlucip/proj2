import pytest
import torch
from torch import tensor

from repro.li_mask import masked_loss, transition


def test_absorbing_and_loss():
    q = transition(3, 2, 0.25)
    torch.testing.assert_close(q, tensor([[.75, 0., .25], [0., .75, .25], [0., 0., 1.]]))
    logits = tensor([[0., 0.], [0., 9.]], requires_grad=True)
    loss = masked_loss(logits, tensor([0, 0]), tensor([2, 0]), 2, 2, 2)
    torch.testing.assert_close(loss, tensor(2.).log() / 2)
    loss.backward()
    assert logits.grad[1].abs().sum().item() == 0
    torch.testing.assert_close(logits.grad[0], tensor([-.25, .25]))


def test_mask_position_and_probability_endpoints():
    torch.testing.assert_close(transition(3, 1, 0.), torch.eye(3))
    torch.testing.assert_close(transition(3, 1, 1.), tensor([[0., 1., 0.]] * 3))
    for m, beta in [(-1, .5), (3, .5), (1, -.1), (1, 1.1)]:
        with pytest.raises(ValueError):
            transition(3, m, beta)


def test_sum_over_masked_grid_uses_supplied_training_horizon():
    logits = tensor([[[1., 3.], [1., 1.]], [[2., 2.], [2., 8.]]]).log()
    y0 = tensor([[1, 0], [0, 0]])
    yt = tensor([[2, 0], [2, 0]])
    loss = masked_loss(logits, y0, yt, m=2, t=3, T=5)
    torch.testing.assert_close(loss, tensor(8 / 3).log() * 0.6)


def test_empty_mask_is_differentiable_zero():
    logits = torch.zeros(2, 3, requires_grad=True)
    y = tensor([0, 1])
    loss = masked_loss(logits, y, y, 3, 1, 7)
    assert loss.item() == 0
    loss.backward()
    torch.testing.assert_close(logits.grad, torch.zeros_like(logits))


@pytest.mark.parametrize(("t", "T"), [(0, 2), (3, 2), (1, 0)])
def test_invalid_training_step(t, T):
    with pytest.raises(ValueError):
        masked_loss(torch.zeros(1, 2), tensor([0]), tensor([2]), 2, t, T)
