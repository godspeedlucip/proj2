import pytest
from torch import tensor, zeros

from repro.li_inputs import check_pair


def test_cross_view_identity():
    v, a, b = zeros(128, 128), ("a", 1), ("b", 1)
    check_pair((v, v), (a, a), "a", a)
    check_pair((v, v), (a, a), "a", None)
    with pytest.raises(ValueError):
        check_pair((v,), (a,), "a", None)
    for keys, subject, f in [
        ((a, b), "a", a),
        ((a, ("a", 2)), "a", a),
        ((a, a), "a", b),
        ((a, a), "a", ("a", 2)),
        ((a, a), "b", None),
    ]:
        with pytest.raises(ValueError):
            check_pair((v, v), keys, subject, f)
    with pytest.raises(ValueError):
        check_pair((v, zeros(512, 512)), (a, a), "a", a)


@pytest.mark.parametrize("keys", [
    None, (), (("a", 1),), (None, None), ("a1", "a1"),
    (("a", None),) * 2, (("a", ""),) * 2, (("a",),) * 2,
])
def test_missing_identity_does_not_prove_a_match(keys):
    v = zeros(128, 128)
    with pytest.raises(ValueError):
        check_pair((v, v), keys, "a", None)


@pytest.mark.parametrize("state", [
    float("nan"), float("inf"), -float("inf"), tensor(float("nan")),
])
def test_reusing_a_nonfinite_key_does_not_prove_a_match(state):
    v, k = zeros(128, 128), ("a", state)
    with pytest.raises(ValueError):
        check_pair((v, v), (k, k), "a", k)


def test_nonfinite_subject_cannot_identify_a_model():
    v, subject = zeros(128, 128), float("inf")
    k = (subject, 1)
    with pytest.raises(ValueError):
        check_pair((v, v), (k, k), subject, None)


def test_zero_is_a_valid_state_identifier():
    v, key = zeros(128, 128), ("a", 0)
    check_pair((v, v), (key, key), "a", key)
    with pytest.raises(ValueError):
        check_pair((v.unsqueeze(0), v), (key, key), "a", key)
