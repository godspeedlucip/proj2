import pytest
from torch import zeros

from repro.wang_inputs import check_slice, check_training_pair, check_views


def test_wang_entries():
    x = zeros(256, 256)
    check_slice(x, x)
    check_slice(x, None)
    with pytest.raises(ValueError, match="128, 128"):
        check_slice(x, zeros(128, 128))
    check_views([(1, 1), (2, 2)] * 5)
    with pytest.raises(ValueError):
        check_views([(1, 1)] * 9)
    with pytest.raises(ValueError):
        check_views([(1, 1)] * 9 + [(2, 1)])


def test_condition_is_one_slice_and_training_needs_a_pair():
    x = zeros(256, 256)
    check_training_pair(x, x)
    with pytest.raises(ValueError, match="y0"):
        check_training_pair(x, None)
    with pytest.raises(ValueError, match="1, 256, 256"):
        check_slice(x.unsqueeze(0), None)
    with pytest.raises(ValueError, match="512, 512"):
        check_slice(zeros(512, 512), None)


def test_training_checks_normalized_values_without_rescaling():
    x = zeros(256, 256)
    check_training_pair(x - 1, x + 1)
    with pytest.raises(ValueError, match="y0"):
        check_training_pair(x, x + 2)
    x[0, 0] = float("nan")
    with pytest.raises(ValueError, match="x"):
        check_training_pair(x, zeros(256, 256))


@pytest.mark.parametrize("counts", [(0, 0), (-1, -1), (1.5, 1.5)])
def test_each_subset_needs_measurements(counts):
    with pytest.raises(ValueError):
        check_views([(4, 4)] * 9 + [counts])
