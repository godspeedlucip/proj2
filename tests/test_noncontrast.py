"""CPU checks. Run from get_data using python -m pytest tests/test_noncontrast.py."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

import heart_grid as heart
import noncontrast_pipeline as pipe
import noncontrast_scan as nc


def test_chooses_only_nc_by_id_or_full_path(tmp_path, monkeypatch):
    key = "Stent_5_7607/Heart_without_contrast_back"
    monkeypatch.setattr(pipe, "PAIRS", tmp_path / "pairs.json")
    pipe.PAIRS.write_text(json.dumps([{"round_no": 1, "series": key}]), encoding="utf8")
    for name in (key, key.replace("without", "with")):
        (tmp_path/name).mkdir(parents=True)
    for selector in (None, ["Stent_5_7607"], [key]):
        assert [p["series"] for p in pipe.selected_pairs(tmp_path, 1, selector)] == [key]
    with pytest.raises(ValueError, match="Without"):
        pipe.selected_pairs(tmp_path, 1, [key.replace("without", "with")])


@pytest.mark.skipif(not pipe.PAIRS.is_file(), reason="Requires the local noncontrast settings package")
def test_registered_geometry_and_views():
    pairs = json.loads(pipe.PAIRS.read_text())
    checks = 0
    for n in range(1, 7):
        grids = heart.read_grids(pipe.SETTINGS/f"round{n}_heart_calibration.csv")
        rows = pipe.table(pipe.SETTINGS/f"round{n}_heart_gt_settings.csv")
        for q in (r for r in pairs if r["round_no"] == n):
            checks += 1
            grid = grids[q["paired"]]
            plan = nc.sampling(q, grid)
            out_center = np.r_[(np.array(heart.SHAPE)-1)/2, 1]
            np.testing.assert_allclose((plan.output_ce @ out_center)[:3], grid.center)
            actual = (plan.output_nc @ out_center)[:3]
            expected = np.array(q["transform"]) @ np.r_[grid.center, 1]
            np.testing.assert_allclose(actual, expected[:3])
            if q["series"] in grids:
                np.testing.assert_allclose(actual, grids[q["series"]].center)
                assert grid.scale == grids[q["series"]].scale
            groups = nc.phase_groups(nc.acquisition(rows[q["paired"]]), pipe.SETTINGS/"cycle.csv")
            assert np.array_equal(np.sort(np.concatenate(list(groups.values()))), np.arange(600))
            # 600 is the excluded minimum. View 599 is one step before it.
            assert 93 in groups[10] and 0 in groups[1] and 599 in groups[2]
    assert checks == 60


def test_direct_and_mask_share_translation(monkeypatch):
    monkeypatch.setattr(heart, "SHAPE", (3, 3, 3))
    transform = np.eye(4)
    transform[:3, 3] = [-1, 1, 0]
    pair = dict(transform=transform, with_shape=[7]*3, with_spacing=[heart.PITCH]*3,
                without_spacing=[heart.PITCH]*3)
    plan = nc.sampling(pair, heart.HeartGrid(1, (3,3,3)))
    data = np.full((7,7,7), -2048, dtype=np.int16)
    data[2,4,3] = 80
    valid = nc.validity(data, plan, pair)
    labels = nc.sample_roi((data==80).astype("u1")*2, plan, labels=True)
    assert valid.sum() == 1 and valid[1,1,1]
    assert labels[1,1,1] == 2 and labels.sum() == 2
    assert nc.to_mu(nc.sample_roi(data, plan))[1,1,1] == pytest.approx(0.0216)


@pytest.mark.parametrize("mode,with_gt", [("recon", False), ("recon", True), ("gt", False)])
def test_projection_reuse_and_output_modes(tmp_path, monkeypatch, mode, with_gt):
    monkeypatch.setattr(heart, "SHAPE", (3,3,3))
    groups = {k: np.array([k-1, k+9]) for k in heart.PHASES}
    projections, saved = [], {}

    class Scan:
        detector = (1,1)
        angles = np.arange(20)
        def __init__(self, *args):
            pass

        def project(self, data, angles):
            projections.append(len(angles))
            return np.full((len(angles),1,1), data[0,0,0], "f4")

        def fdk(self, views, angles):
            return np.full(heart.SHAPE, views.mean(), "f4")

    def capture(directory, stem, a, fmt, poly=None):
        saved[stem] = a.copy()
        (directory/(stem+".tif")).write_bytes(a.tobytes())

    monkeypatch.setattr(pipe, "save", capture)
    monkeypatch.setattr(nc, "NoncontrastScan", Scan)
    monkeypatch.setattr(nc, "read_hu", lambda p,*_: np.full(heart.SHAPE, int(p.name), "i2"))
    monkeypatch.setattr(nc, "projection_input", lambda hu,*_: hu)
    monkeypatch.setattr(nc, "validity", lambda *args: np.ones(heart.SHAPE, bool))
    args = SimpleNamespace(mode=mode, with_gt=with_gt, output_root=tmp_path/"out",
                           output_format="tif", overwrite=False, workers=1, gt_root=None, recon_root=None)
    files = {k:tmp_path/str(k) for k in groups}
    for f in files.values():
        f.touch()
    pair = dict(series="test", review_phases=[])
    job = (tmp_path, None, {}, groups, files, [0.,1.,0.], None, {})
    assert pipe.process_series(args, pair, job) == "complete"
    assert pipe.process_series(args, pair, job) == "skipped_existing"
    assert projections == ([20]*10 if with_gt or mode=="gt" else [2]*10)
    assert ("prior_image" in saved) == (mode=="recon")
    assert ("phase_01_gt" in saved) == (with_gt or mode=="gt")
    if mode == "recon":
        assert np.all(saved["prior_image"] == 5.5)
        assert np.all(saved["phase_03_reconstruction"] == 3)
    if with_gt or mode == "gt":
        assert np.all(saved["phase_02_gt"] == 2)
        with pytest.raises(ValueError, match="distinct"):
            pipe.needs_run(tmp_path/"out/test", "direct", {}, files, True)


def test_import_api_uses_recon_entry_and_exact_key(tmp_path, monkeypatch):
    import generate_round1_noncontrast_recon as entry
    calls = []
    monkeypatch.setattr(entry, "run", lambda kind, args: calls.append((kind, args)))
    key = "Stent_5_7607/Heart_without_contrast_back"
    assert entry.reconstruct_without_contrast(tmp_path, tmp_path/"out", key) == tmp_path/"out"/key
    assert calls[0][0] == "recon" and "--with-gt" in calls[0][1]
    with pytest.raises(ValueError):
        entry.reconstruct_without_contrast(tmp_path, tmp_path/"out", key.replace("without", "with"))


def test_no_scan_on_list_or_wrong_round(tmp_path):
    root = tmp_path/"AHFP-Round-1"
    root.mkdir()
    args = pipe.parse_args("recon", ["--round-root", str(root), "--list"])
    assert args.list and not args.with_gt and args.settings_csv.name == "round1_heart_gt_settings.csv"
    with pytest.raises(SystemExit):
        pipe.parse_args("gt", ["--round-root", str(root), "--settings-csv", "round2_heart_gt_settings.csv", "--list"])
