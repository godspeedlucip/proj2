from unittest.mock import patch

import pytest
import torch

from rstar4d.inference.sliding_window import predict_volume
from rstar_marvel.host import Ablation, predict_host
from rstar_marvel.infer import diagnostic_routes


@pytest.mark.parametrize("fusion", ("concat", "residual"))
@pytest.mark.parametrize("flags", ((True, True), (True, False), (False, True)))
def test_parent_switches_use_the_original_modules_and_correct_context(parent_factory, case, fusion, flags):
    parent = parent_factory(fusion, ablation=Ablation(*flags))
    model = parent.model
    cbct, prior = (torch.tensor(item[None]) for item in (case.sparse_fdk, case.full_fdk))
    seen = {}
    capture = model.conv5.register_forward_hook(lambda module, args, output: seen.update(context=output))
    with patch.object(model.stam, "forward", wraps=model.stam.forward) as stam, \
         patch.object(model, "_prior_features", wraps=model._prior_features) as reference, \
         patch.object(model.pida_da, "forward_volume", wraps=model.pida_da.forward_volume) as pida:
        static = predict_host(parent, cbct, prior)
        assert stam.call_count == int(flags[0])
        assert reference.call_count == pida.call_count == int(flags[1])
        if flags[1]:
            assert pida.call_args.args[-1] is seen["context"]
    capture.remove()
    dynamic = prior[:, None].expand_as(cbct).clone()
    torch.testing.assert_close(predict_host(parent, cbct, dynamic), static)
    if all(flags):
        original = predict_volume(model, case.sparse_fdk, case.full_fdk, parent.normalization,
                                  mode="full", device="cpu", amp=False)
        torch.testing.assert_close(static[0, 0], torch.from_numpy(original))


def test_native_dynamic_reference_and_explicit_a_to_d_agree(parent_factory, case):
    parent = parent_factory()
    cbct = torch.tensor(case.sparse_fdk[None])
    static = torch.tensor(case.full_fdk)
    dynamic = static.expand_as(cbct[0]).clone()
    dynamic[5] += .01
    model = parent.model
    first_inputs = []
    reference_encoder = model.conv1.register_forward_pre_hook(lambda _m, args: first_inputs.append(args[0]))
    with torch.no_grad():
        parent(cbct, dynamic[None])
    reference_encoder.remove()
    main, encoded_ref = first_inputs
    torch.testing.assert_close(main[:, 1:2], encoded_ref[:, 1:2])
    assert torch.count_nonzero(encoded_ref[:, :1]) == 0
    torch.testing.assert_close(main[0, 1, 5, ..., :9, :11], parent.normalize(dynamic[5]))
    torch.testing.assert_close(main[0, 1, 4, ..., :9, :11], parent.normalize(static))
    routes = diagnostic_routes(parent, case, dynamic)
    assert set(routes) == {"A", "B", "C", "D"}
    assert not torch.allclose(routes["A"], routes["B"])
