import json
from pathlib import Path

import pytest
import torch
from torch import tensor, zeros

from repro.wang_inputs import check_slice, check_views
from repro.wang_moco import update
from repro.wang_pipeline import enhance, reconstruct

_PROJECT = Path(__file__).resolve().parents[2]


def test_enhancement_has_no_label_and_reconstruction_needs_views():
    x = zeros(256, 256)
    assert enhance(x, reverse=lambda cond: cond).shape == x.shape
    with pytest.raises(ValueError, match="projections"):
        reconstruct(x, None, None, None, solve=lambda *xs: None)


def test_enhancement_validates_both_sides():
    with pytest.raises(ValueError, match="128, 128"):
        enhance(zeros(128, 128), reverse=lambda x: pytest.fail("unexpected reverse"))
    with pytest.raises(ValueError, match="512, 512"):
        enhance(zeros(256, 256), reverse=lambda x: zeros(512, 512))


def test_incomplete_reconstruction_never_calls_solver():
    groups = [tensor([1.])] * 10
    x = tensor([0.])
    for estimate, views, geometries, fields, missing in [
        (None, [], None, None, "projections"),
        (None, groups, None, None, "geometries"),
        (x, groups, groups[:-1], groups, "geometries"),
        (x, groups, groups[:-1] + [zeros(2)], groups, "geometries"),
        (x, groups[:-1] + [None], groups, groups, "projections"),
        (x, groups, groups, None, "fields"),
        (x, groups, groups, groups[:-1] + [None], "fields"),
        (None, groups, groups, groups, "estimate"),
    ]:
        with pytest.raises(ValueError, match=missing):
            reconstruct(estimate, views, geometries, fields,
                        solve=lambda *args: pytest.fail("unexpected solve"))


@pytest.mark.parametrize(("missing", "bad"), [
    ("projections", [None]),
    ("projections", [zeros(0)]),
    ("geometries", [None]),
    ("geometries", [{}]),
    ("fields", ()),
    ("fields", (lambda z: z, None)),
    ("fields", zeros(0)),
])
def test_missing_record_inside_populated_phase_stops_solver(missing, bad):
    inputs = {name: [tensor([1.])] * 10 for name in ("projections", "geometries", "fields")}
    inputs[missing][2] = bad
    with pytest.raises(ValueError, match=missing):
        reconstruct(zeros(1), **inputs, solve=lambda *args: pytest.fail("unexpected solve"))


def test_solver_uses_unequal_phase_subsets_in_order():
    projections = [tensor([1.]), tensor([3., 5.])] * 5
    geometries = [torch.ones_like(p) for p in projections]
    identity = lambda z: z
    fields = [(identity, identity)] * 10
    seen = []

    def solve(x, measurements, matrices, warps):
        for p, a, (to_k, to_t) in zip(measurements, matrices, warps, strict=True):
            seen.append(len(p))
            x = update(x, p, to_k=to_k, project=lambda z: a * z, w=identity,
                       backproject=lambda r: (a * r).mean().reshape(1), to_t=to_t,
                       inv_v=identity, relaxation=1.)
        return x

    out = reconstruct(zeros(1), projections, geometries, fields, solve=solve)
    assert seen == [1, 2] * 5
    assert out.item() == 4


def test_local_projection_groups_match_original_geometry_rows():
    root = _PROJECT / "data/真实数据/联影-重建-无导丝"
    grouped = root / "FDK/cycel1_2"
    if not grouped.is_dir() or not (root / "Prior").is_dir():
        pytest.skip("local projection archive unavailable")
    # Each exported 3 x 4 matrix has 12 little-endian float32 entries.
    width = 12 * 4
    original = (root / "Prior/pmatrix.raw").read_bytes()
    counts, indices = [], []
    for phase in sorted(grouped.glob("phase_*")):
        files = sorted((phase / "projections_dicom").glob("*.dcm"))
        ids = [int(f.name.split("_")[0]) for f in files]
        matrices = (phase / "pmatrix.raw").read_bytes()
        assert matrices == b"".join(original[i * width:(i + 1) * width] for i in ids)
        counts.append((len(files), len(matrices) // width))
        indices.extend(ids)
    assert sorted(indices) == list(range(len(original) // width))
    check_views(counts)


def test_local_fdk_slice_shapes_and_phase_provenance():
    root = _PROJECT / "outputs/round1_contrast_recon"
    if not (root / "manifest.json").is_file():
        pytest.skip("local FDK archive unavailable")
    tifffile = pytest.importorskip("tifffile")
    series = json.loads((root / "manifest.json").read_text(encoding="utf-8"))["series"]
    assert series
    for case in series:
        assert case["status"] == "complete" and case["calibration_application"] == "post_fdk"
        assert case["phase_shapes_zyx"].keys() == case["phase_view_counts"].keys()
        directory = root.joinpath(*Path(case["output_directory"]).parts[-2:])
        for phase, shape in case["phase_shapes_zyx"].items():
            assert case["phase_view_counts"][phase] > 0
            path = directory / f"phase_{int(phase):02d}_reconstruction.tif"
            with tifffile.TiffFile(path) as stack:
                assert tuple(shape) == stack.series[0].shape
                x = torch.from_numpy(stack.pages[shape[0] // 2].asarray())
            check_slice(x, None)
            assert torch.isfinite(x).all()
