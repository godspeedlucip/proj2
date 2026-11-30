import torch

from rstar_marvel.infer import infer_case, verify_tiling


def test_complete_sequence_and_tiled_inference_without_target(parent_factory, motion_factory, case):
    parent = parent_factory()
    motion = motion_factory()
    full, dynamic, supported, metadata = infer_case(parent, case, motion)
    tiled, _, _, _ = infer_case(parent, case, motion, tile=(2, 16, 16))
    assert full.shape == dynamic.shape == supported.shape == case.sparse_fdk.shape
    assert metadata["group"] == "G1"
    torch.testing.assert_close(full, tiled, atol=1e-6, rtol=1e-5)
    report = verify_tiling(parent, torch.tensor(case.sparse_fdk[None]), dynamic[None], (2, 8, 8), (0, 0, 0))
    assert report["volume"]["relative_l2"] >= 0.
    assert report["seam_max"] is not None and report["interior_max"] is not None
