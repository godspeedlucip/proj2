"""H baseline controls, geometry, and isolation. Run without a GPU or source CT."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
import pytest

import generate_round1_contrast_recon as recon
import prior_h as h

SET = Path(recon.__file__).parent / "settings" / "heart_only"


def test_complete_baseline_and_series_binding(heart_calibration):
    cases = set()
    unmatched = set()
    fallback = set()
    for i in range(1, 7):
        with (SET / f"round{i}_heart_calibration.csv").open(encoding="utf-8-sig", newline="") as fp:
            for row in csv.DictReader(fp):
                if Path(row["series"]).name.startswith("Heart_without_contrast_"):
                    assert row["prior_h_model"] == ""
                    continue
                f = {k.removeprefix("prior_h_"): v for k, v in row.items() if k.startswith("prior_h_")}
                case = f["case"]
                assert case not in cases and case.startswith(f"R{i}_")
                cases.add(case)
                assert f["model"] == h.MODEL and f["calibration"] == "original_polynomial"
                for key in ("beta", "alpha", "f", "g"):
                    assert np.isfinite(float(f[key])) and float(f[key]) > 0
                if int(f["matched"]) == 0:
                    unmatched.add(case)
                if f["g_source"].startswith("projection_only"):
                    assert float(f["g"]) == 1.
                    fallback.add(case)
                config = SET / f.pop("config")
                assert h._digest(config) == f.pop("config_sha256")
                ref = json.loads(config.read_text(encoding="utf-8"))
                assert float(f["target_a"]) == pytest.approx(float(f["c"]) * ref["A_ref"] / ref["C_ref"])
                assert float(f["a"]) == pytest.approx(float(f["target_a"]), rel=2e-5)
                path = SET / f.pop('file')
                assert h._digest(path) == f.pop('sha256')
                with np.load(path, allow_pickle=False) as z:
                    meta = json.loads(str(z['spec']))
                    assert meta['series'] == f"round{i}/" + row['series']
                    assert meta['fields'] == f
                    assert meta['seed_a'] == int(row['prior_noise_seed_a'])
                    assert meta['seed_b'] == int(row['prior_noise_seed_b'])
                    assert z["tracks"].shape == (9, 600, 2)
                    assert z["points"].shape == (10, 9, 3)
                    np.testing.assert_array_equal(z["row_den"], np.maximum(z["row_max"], np.float32(.36*z["q95"])))
                    assert all(f'high_p{ph}' in z for ph in range(1,11))
                    assert z["clean_check"].shape == z["final_check"].shape == (9, 3)
    assert len(cases) == 63
    assert unmatched == {"R1_04", "R1_06", "R1_07", "R1_08"}
    assert "R6_01" in fallback and len(fallback) == 5


def test_beta_only_adjusts_material_and_alpha_only_adjusts_residual():
    x = np.ones((1, 2, 4), dtype="f4")
    q = np.zeros_like(x)
    q[0, 0, 1:3] = [1., 2.]
    roi = np.s_[:, :1, 1:3]
    delta = np.array([[[-3., .5]]], dtype="f4")
    output = h.calibrated_lines(x, q, roi, delta, beta=2., alpha=1.5)
    np.testing.assert_array_equal(x, [[[1., 3., 5., 1.], [1.]*4]])
    np.testing.assert_array_equal(output, [[[1., 0., 5.75, 1.], [1.]*4]])
    np.testing.assert_array_equal(output[q == 0], x[q == 0])


def test_h_cache_needs_components_and_never_requires_sparse_phases(tmp_path):
    signature = dict(output_format="tif", prior_noise=dict(profile="iso", contrast=dict(model=h.MODEL)))
    for name in ("prior_image", "prior_image_clean", "prior_noise_streak", "prior_noise_grain"):
        (tmp_path / f"{name}.tif").write_bytes(b"test")
    (tmp_path / "reconstruction_config.json").write_text(
        json.dumps(dict(signature, prior_noise_result={"model":h.MODEL})), encoding="utf-8")
    assert recon.outputs_current(tmp_path, tuple(range(1, 11)), signature)
    assert not recon.outputs_current(tmp_path, (), dict(signature, prior_noise=dict(profile="native")))
    (tmp_path / 'prior_noise_grain.tif').write_bytes(b'')
    assert not recon.outputs_current(tmp_path, (), signature)


@pytest.mark.parametrize("mode", ["contrast", "h", "legacy-contrast", "iso", "native"])
def test_noise_modes_parse(monkeypatch, mode):
    args = ["recon", "--round-root", ".", "--cycle-csv", "cycle.csv", "--settings-csv", "settings.csv",
            "--calibration-csv", "cal.csv", "--output-root", "out", "--prior-noise", mode]
    monkeypatch.setattr(sys, "argv", args)
    assert recon.parse_args().prior_noise == mode
