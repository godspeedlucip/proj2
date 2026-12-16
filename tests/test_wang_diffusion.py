import pytest
import torch
from torch import tensor

from repro.wang_diffusion import noise_loss, noisy, posterior


def test_conditional_noise():
    a, y, e = tensor([0.5, 0.5]), tensor([2.]), tensor([0.])
    torch.testing.assert_close(noisy(y, e, a, 2), tensor([1.]))
    mu, var = posterior(y, noisy(y, e, a, 1), a, 1)
    torch.testing.assert_close(mu, y)
    assert var.item() == 0
    seen = []

    def spy(yt, x, t):
        seen.append((yt.item(), x.item(), t))
        return tensor([1.])

    assert noise_loss(spy, y, e, 2, e, 3.).item() == 3
    assert seen == [(2., 0., 2)]


def test_posterior_uses_distinct_previous_product_and_current_step():
    a = tensor([0.25, 0.64, 0.1])
    y = tensor([2.])
    torch.testing.assert_close(noisy(y, tensor([1.]), a, 2), tensor([0.8 + 0.84**0.5]))
    mu, var = posterior(y, tensor([5.]), a, 2)
    # Coefficients of y0 and yt are 3/14 and 5/7.
    torch.testing.assert_close(mu, tensor([4.]))
    torch.testing.assert_close(var, tensor(9 / 28))


def test_loss_sums_pixels_and_preserves_gradients():
    prediction = tensor([1., 3.], requires_grad=True)
    eps = tensor([2., 1.])
    loss = noise_loss(lambda yt, x, t: prediction, eps, eps, 1, eps, 2.)
    assert loss.item() == 10
    loss.backward()
    torch.testing.assert_close(prediction.grad, tensor([-4., 8.]))


@pytest.mark.parametrize("t", [0, -1, 3])
def test_steps_are_one_based_and_bounded_by_the_given_schedule(t):
    y, a = tensor([1.]), tensor([.5, .5])
    for fn in (noisy, posterior):
        with pytest.raises(ValueError):
            fn(y, y, a, t)


def test_invalid_coefficients_and_mismatched_shapes_fail_explicitly():
    y = tensor([1., 2.])
    with pytest.raises(ValueError):
        noisy(y, y, tensor([1.1]), 1)
    with pytest.raises(ValueError):
        posterior(y, y, tensor([1.]), 1)
    with pytest.raises(ValueError):
        noise_loss(lambda yt, x, t: tensor([0.]), y, y, 1, y, 1.)
