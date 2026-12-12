"""Spatial contracts for the isotropic heart profile."""
import csv
import numpy as np
import pytest
import generate_round1_contrast_recon as recon


def test_named_settings_require_matching_isotropic_geometry(tmp_path):
    from dataclasses import asdict
    path = tmp_path / "round2_heart_gt_settings.csv"
    fields = dict(series="animal/heart", **asdict(recon.SeriesSettings()))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerow(fields)
    with pytest.raises(FileNotFoundError, match="calibration"):
        recon.load_series_settings(path)


def test_fitting_uses_extent_of_union_and_one_scale():
    import heart_grid as h
    boxes = np.array([[[0, 200], [20, 100], [11, 70]], [[8, 208], [30, 110], [11, 70]]])
    fit = h.fit_boxes(boxes, [1, 1, 1], [220, 110, 70])
    assert fit["scale"] == pytest.approx((256 * .456449 - 10) / 208)
    assert fit["center"] == pytest.approx([103.5, 64.5, 40])
    assert fit["margin"][0] == pytest.approx(5)
    assert fit["native"] == pytest.approx([200, 80, 59])


def test_output_center_and_projection_center_agree():
    import heart_grid as h
    geom = h.HeartGrid(2., (2., 3., 4.))
    spacing = np.array([.5, 1., 1.5])
    scale, offset = geom.output_sampling(spacing)
    np.testing.assert_allclose(offset + scale * ((np.array(h.SHAPE)-1)/2), [2,3,4])
    plan = geom.projection_sampling((7,8,9), spacing)
    np.testing.assert_allclose(plan.off_origin, [1,1,0])
    np.testing.assert_allclose(plan.stride * spacing * 2, .456449)
    np.testing.assert_allclose(h.PROJECTION_PITCH, [.456449,.2282245,.2282245])


def test_symmetric_padding_both_far_edges():
    import heart_grid as h
    sample = np.arange(20).reshape(1,4,5)
    expected = sample[:, [1, 0, 0, 1, 2, 3, 3, 2], :]
    result = h.pad_detector(sample, 2, 1)
    np.testing.assert_array_equal(result[:, :, 1:-1], expected)
    np.testing.assert_array_equal(result[:,:,0], result[:,:,1])
    np.testing.assert_array_equal(result[:,:,-1], result[:,:,-2])


def test_mask_and_cpu_gt_follow_calibrated_roi(monkeypatch):
    import heart_grid as h
    import generate_round1_contrast_mask as masks
    import generate_round1_contrast_gt_direct as direct
    monkeypatch.setattr(h, "SHAPE", (3, 3, 3))
    settings = recon.SeriesSettings(heart_grid=h.HeartGrid(2., (2, 3, 4)))
    spacing = (h.PITCH/2,) * 3
    source = np.zeros((6, 7, 8), np.int16)
    source[2, 3, 4] = 7
    resampled, pitch = masks.make_phase_mask(source, spacing, settings)
    assert resampled.shape == (3, 3, 3)
    assert resampled[1, 1, 1] == 7 and np.count_nonzero(resampled) == 1
    source.fill(-2048)
    source[2, 3, 4] = 0
    gt, gt_pitch, valid = direct.sample_phase_gt(source, spacing, settings)
    assert pitch == gt_pitch == (h.PITCH,) * 3
    assert valid.sum() == 1 and valid[1, 1, 1] == 1
    assert gt[1, 1, 1] == pytest.approx(0.02)


def test_readback_affine_and_labelled_axes(tmp_path, monkeypatch):
    import heart_grid as h
    import nibabel as nib
    import tifffile
    import json
    monkeypatch.setattr(h, "SHAPE", (4, 5, 6))
    volume = np.arange(120, dtype=np.float32).reshape(h.SHAPE)
    h.save_volume(volume, tmp_path, "heart", "both")
    nii = nib.load(str(tmp_path / "heart.nii.gz"))
    with tifffile.TiffFile(tmp_path / "heart.tif") as tf:
        matrix = json.loads(tf.imagej_metadata["Info"])["index_zyx_to_xyz_mm"]
        np.testing.assert_allclose(nii.affine, matrix, atol=1e-6)
        np.testing.assert_allclose(nii.affine @ [1.5, 2, 2.5, 1], [0, 0, 0, 1], atol=1e-6)
        assert nii.header.get_xyzt_units()[0] == "mm"
        assert tf.series[0].axes == "ZYX"
        np.testing.assert_array_equal(nii.dataobj, tf.asarray())
