import pytest
import torch
from torch import tensor

from repro.wang_moco import update


def test_subset_update():
    trace = []

    def op(tag):
        def record(z):
            trace.append(tag)
            return z
        return record

    names = ["to_k", "project", "w", "backproject", "to_t", "inv_v"]
    ops = {s: op(s) for s in names}
    x = tensor([2.])
    assert update(x, tensor([5.]), **ops, relaxation=1.).item() == 5
    assert trace == names
    torch.testing.assert_close(update(x, x, **ops, relaxation=1.), x)
    with pytest.raises(ValueError, match="projection"):
        update(x, tensor([1., 2.]), **ops, relaxation=1.)


def test_noncommuting_operators_and_relaxation():
    x = tensor([2., 1.])
    a = tensor([[2., 1.], [0., 3.]])
    result = update(
        x, tensor([7., 5.]),
        to_k=lambda z: z.flip(0),
        project=lambda z: a @ z,
        w=lambda r: tensor([1., 2.]) * r,
        backproject=lambda r: a.T @ r,
        to_t=lambda z: tensor([[0., 1.], [1., 1.]]) @ z,
        inv_v=lambda z: tensor([2., 4.]) * z,
        relaxation=0.5,
    )
    # Residual (3, -1), weighted backprojection (6, -3), correction (-6, 12).
    torch.testing.assert_close(result, tensor([-1., 7.]))
    torch.testing.assert_close(x, tensor([2., 1.]))
