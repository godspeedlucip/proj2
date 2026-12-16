from functools import partial

import pytest
import torch
from torch import tensor, zeros

from repro.li_decode import predict_field
from repro.li_pipeline import infer


def test_subject_specific_field_only():
    v, k = zeros(128, 128), ("a", 1)

    def only_views(pair):
        assert len(pair) == 2
        return tensor([1.])

    assert infer((v, v), (k, k), subject="a", predictor=only_views).item() == 1
    with pytest.raises(ValueError):
        infer((v, v), (k, k), subject="b", predictor=only_views)


def test_unverified_state_stops_before_sampling():
    v = zeros(128, 128)
    with pytest.raises(ValueError):
        infer((v, v), (("a", 1), ("a", 2)), subject="a",
              predictor=lambda pair: pytest.fail("unexpected prediction"))


def test_infer_with_bound_decoder_needs_no_reference_volume():
    v, k = zeros(128, 128), ("a", 5)
    predictor = partial(
        predict_field,
        encode=lambda pair: torch.stack([view[0, 0] for view in pair]),
        reverse=lambda z, start: start - z.long(),
        lookup=lambda ids: tensor([1., 2.])[ids],
        decode=lambda q: q - 1.,
        shape=(2,), mask_id=2,
    )
    out = infer((v + 2, v + 1), (k, k), subject="a", predictor=predictor)
    torch.testing.assert_close(out, tensor([0., 1.]))
