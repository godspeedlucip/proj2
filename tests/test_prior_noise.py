"""Regression checks for the measured NC Prior model. No GPU or patient files needed."""
import csv
from dataclasses import replace
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile

import generate_round1_contrast_recon as recon
import heart_grid as heart
import prior_noise as noise


SETTINGS = Path(recon.__file__).parent / "settings" / "heart_only"
SERIES = "Stent_3_7550/Heart_with_contrast_back"


@pytest.fixture
def native(tmp_path, heart_calibration):
    path = SETTINGS / "round1_heart_calibration.csv"
    grid = heart.read_grids(path)[SERIES]
    settings = recon.SeriesSettings(heart_grid=grid, max_phase=10, external_metal_crop_csv="crop.csv")
    return noise.load_noise(path, SERIES, "native", settings, tmp_path)


def test_six_rounds_keep_separate_calibrations(heart_calibration):
    n = fitted = no_mask = 0
    for i in range(1, 7):
        path = SETTINGS / f"round{i}_heart_calibration.csv"
        with path.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == len({row["series"] for row in rows})
        for row in rows:
            if Path(row["series"]).name.startswith("Heart_without_contrast_"):
                assert row["prior_noise_model"] == ""
                continue
            n += 1
            assert row["prior_noise_model"] == "NC_PG_1"
            assert row["prior_noise_seed_a"] != row["prior_noise_seed_b"]
            assert float(row["prior_noise_iso_f"]) > 0 and float(row["prior_noise_native_f"]) > 0
            assert int(row["prior_noise_native_phases"]) == (11 if i == 1 else 10)
            assert row["prior_noise_iso_image_gain"] in ("fit", "projection_only")
            g = row["prior_noise_native_image_gain"]
            fitted += g not in ("fit", "projection_only")
            no_mask += g == "projection_only"
    assert (n, fitted, no_mask) == (63, 10, 1)


def test_native_reference_mapping_and_detector_noise(native):
    assert native.factor == pytest.approx(1.0257166893369063)
    assert native.image_gain == pytest.approx(1.051193709805155)
    indices = recon.phase_indices(SETTINGS / "cycle.csv", tuple(range(1, 12)), max_phase=11)
    native.check_mapping(indices)
    indices[1] = indices[1][:-1]
    with pytest.raises(ValueError, match="cycle"):
        native.check_mapping(indices)
    line = np.linspace(.1, 7, 64 * 64, dtype=np.float32).reshape(64, 64)
    a = noise.projection_delta(line, 77, native)
    b = noise.projection_delta(line, 77, native)
    assert np.isfinite(a).all() and a.std() > 0
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, noise.projection_delta(line, 78, native))
    rev = replace(native, seed_a=native.seed_b, seed_b=native.seed_a)
    np.testing.assert_allclose(a, -noise.projection_delta(line, 77, rev), atol=1.e-7)
    with pytest.raises(ValueError):
        noise.projection_delta(line, -1, native)


def test_gain_applied_once_and_inputs_unchanged(native):
    base = np.full((3, 24, 24), .021, dtype=np.float32)
    delta = np.linspace(-.002, .002, base.size, dtype=np.float32).reshape(base.shape)
    out, info = noise.combine(base, delta, native)
    np.testing.assert_allclose(out - base, delta * native.fdk_gain * native.image_gain, atol=3.e-9)
    assert info["image_gain_source"] == "calibration_csv"
    np.testing.assert_array_equal(base, np.full_like(base, .021))
    frozen, info = noise.combine(base, delta, replace(native, image_gain="projection_only"))
    assert info["image_gain"] == 1.
    np.testing.assert_array_equal(frozen, base + np.float32(native.fdk_gain) * delta)


def test_fit_uses_soft_tissue_slices_and_handles_missing_sites(native, monkeypatch):
    monkeypatch.setattr(noise, "TRAIN_Z", tuple(range(6)))
    clean = np.full((6, 56, 56), .022, np.float32)
    frozen = clean + np.random.default_rng(27).normal(0, .0006, clean.shape).astype("f4")
    mask = np.ones_like(clean, bool)
    cfg = replace(native, spacing=(heart.PITCH,) * 3, image_gain="fit")
    gain, source, z = noise.fit_image_gain(clean, frozen, mask, cfg)
    assert source == "fitted_on_prior" and 0 < gain < 4 and len(z) == 6
    mask[0] = False
    gain, source, z = noise.fit_image_gain(clean, frozen, mask, cfg)
    assert gain == 1 and source == "projection_only_insufficient_tissue"


def test_fdk_padding_and_filter(monkeypatch):
    inputs = []

    def fdk(lines, roi, angles, **kwargs):
        inputs.append((lines, kwargs))
        return np.ones(heart.SHAPE, dtype=np.float32)

    alg = SimpleNamespace(fdk=fdk)
    monkeypatch.setitem(sys.modules, "tigre", SimpleNamespace(algorithms=alg))
    monkeypatch.setitem(sys.modules, "tigre.algorithms", alg)
    monkeypatch.setattr(heart, "SHAPE", (2, 2, 2))
    scan = SimpleNamespace(settings=recon.SeriesSettings(padding_row_pixels=1, padding_col_pixels=1),
                           roi=None, angles=np.array([0, 1]))
    lines = np.ones((2, 3, 4), np.float32)
    noise._ram_lak(lines, scan, noise=False)
    noise._ram_lak(lines, scan, noise=True)
    assert all(k == dict(filter="ram_lak", dowang=False) for _, k in inputs)
    assert inputs[0][0].sum() == 60 and inputs[1][0].sum() == 24
    assert not inputs[1][0][:, :, 0].any()


def test_native_and_iso_metadata(tmp_path, monkeypatch, native):
    monkeypatch.setattr(heart, "SHAPE", (4, 5, 6))
    for pitch in [native.spacing, (heart.PITCH,) * 3]:
        image = np.zeros(heart.SHAPE, np.float32)
        heart.save_volume(image, tmp_path, "vol", "both", spacing=pitch)
        with tifffile.TiffFile(tmp_path / "vol.tif") as stack:
            meta = json.loads(stack.imagej_metadata["Info"])
        assert meta["spacing_zyx_mm"] == list(pitch)
        affine = heart.nib.load(str(tmp_path / "vol.nii.gz")).affine
        np.testing.assert_allclose(affine, meta["index_zyx_to_xyz_mm"], atol=1e-6)
        np.testing.assert_allclose(affine @ [1.5, 2, 2.5, 1], [0, 0, 0, 1], atol=1e-6)
    sample = np.ones((3, 4, 5), np.float32)
    np.testing.assert_array_equal(noise._native_double_xy(sample), np.ones((3, 8, 10), np.float32))
    sample = np.random.default_rng(25).random(sample.shape, dtype=np.float32)
    expected = noise.nd.zoom(sample, (1, 2, 2), order=1, grid_mode=True, mode="nearest")
    np.testing.assert_allclose(noise._native_double_xy(sample), expected, atol=1e-7)


def test_skip_requires_both_files_and_matching_noise_signature(tmp_path, native):
    signature = dict(output_format="tif", prior_noise=native.signature)
    (tmp_path / "prior_image.tif").write_bytes(b"test")
    config = dict(signature, prior_noise_result={"image_gain": native.image_gain})
    (tmp_path / "reconstruction_config.json").write_text(json.dumps(config), encoding="utf-8")
    assert not recon.outputs_current(tmp_path, (1, 2), signature)
    (tmp_path / "prior_image_clean.tif").write_bytes(b"test")
    assert recon.outputs_current(tmp_path, (1, 2), signature)
    signature["prior_noise"]["fields"]["seed_a"] = "3"
    assert not recon.outputs_current(tmp_path, (1, 2), signature)


def test_native_far_edge_keeps_detector_order(monkeypatch):
    captured = []
    monkeypatch.setattr(heart, "SHAPE", (3, 3, 3))

    def fake(lines, *args, **kwargs):
        captured.append(lines)
        return np.ones(heart.SHAPE, dtype=np.float32)

    alg = SimpleNamespace(fdk=fake)
    monkeypatch.setitem(sys.modules, "tigre", SimpleNamespace(algorithms=alg))
    monkeypatch.setitem(sys.modules, "tigre.algorithms", alg)
    scan = object.__new__(noise.NativePriorScan)
    scan.settings = recon.SeriesSettings(padding_row_pixels=2, padding_col_pixels=2)
    scan.roi, scan.angles = None, np.array([0])
    data = np.arange(12, dtype=np.float32).reshape(1, 3, 4)
    noise._ram_lak(data, scan, noise=False)
    expected = data[:, [1, 0, 0, 1, 2, 1, 2], :][:, :, [1, 0, 0, 1, 2, 3, 2, 3]]
    np.testing.assert_array_equal(captured[0], expected)


def test_iso_noise_is_not_applied_to_sparse_phases(native, tmp_path, monkeypatch):
    """Only the complete 600-view Prior may consume the NC_PG_1 gain."""
    grid = heart.HeartGrid(1., (1., 1., 1.))
    settings = recon.SeriesSettings(heart_grid=grid, max_phase=10, n_detector_rows=1, n_detector_cols=1,
                                    padding_row_pixels=0, padding_col_pixels=0)
    cfg = replace(native, profile="iso", phases=10, spacing=(heart.PITCH,) * 3)
    indices = recon.phase_indices(SETTINGS / "cycle.csv", tuple(range(1, 11)), max_phase=10)
    phase_files = {i: tmp_path / str(i) for i in indices}
    seen = {}

    class Scan:
        geo = SimpleNamespace(offOrigin=np.zeros(3))
        angles = np.arange(600)

        def project(self, path, angles):
            return np.full((len(angles), 1, 1), int(path.name), "f4"), None

        def fdk(self, views, angles):
            return views[:1]

    def full(views, scan, polynomial, noise_cfg, directory):
        np.testing.assert_array_equal(views[:, 0, 0], cfg.views["phase_10"])
        return views[:1], views[:1] + 30, {"image_gain": 1., "image_gain_source": "test"}

    def save(data, directory, stem, *args, **kwargs):
        seen[stem] = data.item()

    monkeypatch.setattr(heart, "HeartScan", lambda *args: Scan())
    monkeypatch.setattr(heart, "save_volume", save)
    monkeypatch.setattr(noise, "reconstruct", full)
    recon.process_series(tmp_path, phase_files, tmp_path, indices, np.poly1d([1., 0.]),
                         0., 0., settings=settings, apply_calibration=True, noise=cfg)
    assert seen["prior_image_clean"] == 1 and seen["prior_image"] == 31
    for i in indices:
        assert seen[f"phase_{i:02d}_reconstruction"] == i
