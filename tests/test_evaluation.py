import math

import pytest
from torch import tensor

from repro.evaluation import field_scores, roi_scores


def test_paper_metrics():
    r = roi_scores(tensor([4., 4., 0.]), tensor([3., 5., 9.]),
                   tensor([True, True, False]))
    assert r["rmse"] == 1 and r["psnr"] == pytest.approx(12.0412, abs=1e-4)
    f = field_scores(tensor([0., 0.]), tensor([-1., 1.]))
    assert f["mae"] == f["mse"] == f["rmse"] == 1


def test_roi_excludes_both_outside_peak_and_outside_errors():
    roi = tensor([[True, False], [False, True]])
    ref = tensor([[5, 100], [30, 4]])
    pred = tensor([[4., float("nan")], [-42., 5.]])
    assert roi_scores(ref, pred, roi) == pytest.approx({"rmse": 1., "psnr": 13.97940009})
    assert roi_scores(ref, ref, roi)["psnr"] == math.inf


def test_component_metrics_have_different_reductions():
    scores = field_scores(tensor([1, 2, 3]), tensor([1, -1, 6]))
    assert scores == pytest.approx({"mae": 2., "mse": 6., "rmse": math.sqrt(6)})


def test_undefined_roi_or_psnr_is_explicit():
    y = tensor([1., 2.])
    for roi in [tensor([False, False]), tensor([True]), tensor([1, 0])]:
        with pytest.raises(ValueError):
            roi_scores(y, y, roi)
    with pytest.raises(ValueError):
        roi_scores(-y, y, tensor([True, True]))


def test_invalid_components_are_not_collapsed_or_broadcast():
    for ref, pred in [
        (tensor([[1., 2.]]), tensor([[1., 2.]])),
        (tensor([]), tensor([])),
        (tensor([1.]), tensor([1., 2.])),
        (tensor([1.]), tensor([float("nan")])),
    ]:
        with pytest.raises(ValueError):
            field_scores(ref, pred)
