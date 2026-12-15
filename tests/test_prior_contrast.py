"""LV_WIDE_1 calibration and branch tests. Run in get_data without TIGRE or a CT archive."""
import csv
from dataclasses import replace
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import generate_round1_contrast_recon as recon
import heart_grid as heart
import prior_contrast as contrast
import prior_noise as pg
from contrast_residual import DEFAULTS, _axial_weights, _validated
from prior_contrast_views import _soft_mask

SETTINGS = Path(recon.__file__).parent / "settings" / "heart_only"


def test_coverage_and_fallback(heart_calibration):
    total = 0
    fallback = []
    for i in range(1, 7):
        with (SETTINGS / f"round{i}_heart_calibration.csv").open(encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                if Path(row["series"]).name.startswith("Heart_without_contrast_"):
                    assert row["prior_contrast_model"] == ""
                    continue
                total += 1
                assert row["prior_contrast_model"] == contrast.MODEL
                assert row["prior_contrast_mode"] in {"lv", "grain_only"}
                if row["prior_contrast_mode"] == "grain_only":
                    fallback.append((i, row["series"]))
                assert float(row["prior_contrast_time_scale"]) == .45
                assert (SETTINGS / row["prior_contrast_config"]).is_file()
    assert total == 63
    assert fallback == [(6, "Control_1_7569/Heart_with_contrast_back")]


def test_config_includes_mask_and_contrast_inputs(tmp_path, heart_calibration):
    path = SETTINGS / "round1_heart_calibration.csv"
    series = "Stent_3_7550/Heart_with_contrast_back"
    settings = recon.SeriesSettings(heart_grid=heart.read_grids(path)[series], max_phase=10,
                                    external_metal_crop_csv="crop.csv")
    cfg = pg.load_noise(path, series, "native", settings, tmp_path)
    with pytest.raises(ValueError, match="mask phases"):
        contrast.configure(cfg, path, series, tmp_path)
    for p in [1, 5]:
        (tmp_path / f"IM{p:05d}_mask.nii.gz").touch()
    new = contrast.configure(cfg, path, series, tmp_path)
    assert new.image_gain == "projection_only"
    assert cfg.image_gain != new.image_gain
    spec = new.signature["contrast"]
    assert spec["parameters"] == DEFAULTS
    assert len(new.signature["masks"]) == 2
    assert contrast._read_bank(spec)["paired"].shape == (9, 600, 113, 113)
    signature = dict(prior_noise=new.signature, output_format="tif")
    saved = dict(signature, prior_noise_result={"mode": "lv"})
    (tmp_path / "reconstruction_config.json").write_text(json.dumps(saved), encoding="utf-8")
    for stem in ["prior_image", "prior_image_clean", "prior_noise_streak"]:
        (tmp_path / (stem + ".tif")).write_bytes(b"test")
    assert not recon.outputs_current(tmp_path, (1, 5), signature)
    (tmp_path / "prior_noise_grain.tif").write_bytes(b"test")
    assert recon.outputs_current(tmp_path, (1, 5), signature)
    spec["parameters"]["gain"] = .75
    assert not recon.outputs_current(tmp_path, (1, 5), signature)


def test_phase_interpolation_wrap_and_depth():
    d = {1: np.array([.7]), 10: np.array([-.7])}
    assert _soft_mask(11, d, 1.4)[0] == pytest.approx(.5)
    a, b, c = _axial_weights(np.array([168, 231], dtype="f4"), DEFAULTS)
    assert a[0] == pytest.approx((1.04-.325)*2.65)
    assert b[1] > b[0]
    np.testing.assert_allclose(c, [.42, .275], atol=1e-6)
    with pytest.raises(ValueError):
        _validated(dict(gate_factor=0.))
    with pytest.raises(ValueError):
        _validated(dict(gain=float("nan")))


def test_readout_uses_structured_transmission_and_single_gain(monkeypatch, tmp_path, heart_calibration):
    series = "Control_1_7569/Heart_with_contrast_back"
    path = SETTINGS / "round6_heart_calibration.csv"
    settings = recon.SeriesSettings(heart_grid=heart.read_grids(path)[series], max_phase=10,
                                    external_metal_crop_csv="crop.csv")
    cfg = pg.load_noise(path, series, "native", settings, tmp_path, projection_only=True)
    cfg = contrast.configure(cfg, path, series, tmp_path)
    assert cfg.signature["contrast"]["mode"] == "grain_only"
    cfg = replace(cfg, views={"incident_net_adu": np.array([10., 10.])}, fdk_gain=2.)
    cfg.signature["contrast"]["transmission_roi_yx"] = [[0,2,1],[0,2,1]]
    table = dict(fit_transmission=np.array([1, 0]), reference_q75_net_adu=np.array([5., 3.]))
    orig = np.ones((2,2,2), dtype="f4")
    lines = orig + 1.
    monkeypatch.setattr(contrast, "_view_table", lambda *args: table)
    monkeypatch.setattr(contrast, "_project", lambda *args: (orig, lines, {"applied":True}))
    monkeypatch.setattr(pg, "_ram_lak", lambda x, scan, noise: x)
    def readout(data, setup):
        np.testing.assert_array_equal(data, lines)
        assert setup.factor == pytest.approx(.5*np.exp(2.))
        return np.full_like(data, .25)
    monkeypatch.setattr(pg, "noise_stack", readout)
    monkeypatch.setitem(sys.modules, "cv2", SimpleNamespace(getNumThreads=lambda: 1, setNumThreads=lambda n: None))
    volumes, info = contrast.reconstruct(None, tmp_path, {}, {}, np.poly1d([3., 0.]), cfg)
    np.testing.assert_allclose(volumes["prior_image_clean"], 3.)
    np.testing.assert_allclose(volumes["prior_noise_streak"], 1.)
    np.testing.assert_allclose(volumes["prior_noise_grain"], .5)
    np.testing.assert_allclose(volumes["prior_image"], 4.5)
    assert info["image_gain"] == 1.


def test_grain_only_has_no_lv_dependency(monkeypatch):
    monkeypatch.setattr(contrast, "project_native", lambda scan, path, ids:
                        (None, np.ones((len(ids), 2, 2), dtype="f4")))
    scan = SimpleNamespace(angles=np.zeros(2), settings=SimpleNamespace(n_detector=(2,2)))
    t, s, info = contrast._project(scan, None, {1: None}, {1: np.arange(2)}, None, {"mode":"grain_only"})
    assert not info["applied"] and info["reason"] == "configured_grain_only"
    np.testing.assert_array_equal(t, s)
