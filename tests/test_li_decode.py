import pytest
import torch
from torch import tensor

from repro.li_decode import deform, predict_field


def test_field_then_warp():
    def reverse(z, initial):
        assert z == "Z" and initial.tolist() == [2, 2]
        return tensor([0, 1])

    f = predict_field(("v1", "v2"), encode=lambda v: "Z", reverse=reverse,
                      lookup=lambda ids: tensor([1., -1.])[ids],
                      decode=lambda q: q, shape=(2,), mask_id=2)
    out = deform(tensor([3., 7.]), tensor([0., 1.]), f,
                 sample=lambda ct, g: ct[g.long()])
    assert out.tolist() == [7., 3.]


def test_both_views_condition_sampling_then_lookup_precedes_decoding():
    views = (tensor([1]), tensor([2]))

    def reverse(z, initial):
        assert z.tolist() == [1, 2]
        torch.testing.assert_close(initial, tensor([[9, 9]]))
        return tensor([[1, 0]])

    f = predict_field(views, encode=torch.cat, reverse=reverse,
                      lookup=lambda ids: tensor([3., 5.])[ids],
                      decode=lambda q: q * 2, shape=(1, 2), mask_id=9)
    torch.testing.assert_close(f, tensor([[10., 6.]]))


@pytest.mark.parametrize("codes", [tensor([2, 0]), tensor([-1, 0]), tensor([0])])
def test_unfinished_or_invalid_sampling_cannot_be_decoded(codes):
    with pytest.raises(ValueError):
        predict_field(("a", "b"), encode=lambda v: v, reverse=lambda z, init: codes,
                      lookup=lambda ids: pytest.fail("unexpected lookup"),
                      decode=lambda q: q, shape=(2,), mask_id=2)


def test_no_accidental_broadcast_of_a_displacement():
    with pytest.raises(ValueError):
        deform(tensor([3., 7.]), tensor([0., 1.]), tensor([1.]), sample=lambda ct, g: g)
