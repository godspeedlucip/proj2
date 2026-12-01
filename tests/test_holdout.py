from pathlib import Path
import tempfile
import unittest

import numpy as np
import tifffile

from piccs.cases import grid, split_views
from piccs.run import prepared_fit
from piccs.solver import residual, SolverConfig, solve_phase
from tests.test_solver import MatrixOps


class HoldoutTest(unittest.TestCase):
    def test_heldout_changes_do_not_change_fit_signature_or_result(self):
        with tempfile.TemporaryDirectory() as p:
            path = Path(p) / "projections.tif"
            data = np.full((10, 2, 2), 25, dtype=np.uint16)
            rows = [dict(view_id=i, phase=i % 2 + 1) for i in range(10)]
            case = dict(key="real-fixture", domain="raw_uint16", shape=list(data.shape),
                        measurement=str(path), rows=rows)
            fit, held = split_views(rows, "every5")
            self.assertEqual(held, [8, 9])
            before = []
            for v in (3, 500):
                data[held] = v
                tifffile.imwrite(path, data, photometric="minisblack")
                state, key = prepared_fit(case, fit)
                from piccs.cases import read_lines
                lines, mask = read_lines(case, fit, state)
                self.assertTrue(mask.all())
                rays = lines[:, 0, 0]
                ops = MatrixOps(np.ones((10, 1)))
                prior = np.full((1, 1, 1), rays.mean())
                x, _ = solve_phase(rays, fit, ops, prior, (1.,1.,1.),
                                   SolverConfig(max_outer=1, tv_backend="numpy"))
                before.append((state, key, x))
            self.assertEqual(before[0][:2], before[1][:2])
            np.testing.assert_array_equal(before[0][2], before[1][2])

    def test_pair_mask_removes_unavailable_rays(self):
        r = residual(np.array([4., 1e6, 3.]), np.array([2., -2., 3.]),
                     np.array([True, False, True]))
        self.assertAlmostEqual(r["relative"], np.sqrt(4 / 13))
        self.assertEqual(r["valid"], 2)


    def test_real_evaluation_pipeline_on_small_calibrated_fixture(self):
        from unittest.mock import patch
        from piccs.cases import inspect_case
        from piccs.evaluate import evaluate_real
        from piccs.io import load_json, save_json
        from piccs.operators import available_cuda
        from piccs.phantom import generate_phantom
        from piccs.run import reconstruct
        if not available_cuda():
            self.skipTest("TIGRE CUDA unavailable")
        with tempfile.TemporaryDirectory() as p:
            root = Path(p)
            generate_phantom(root)
            case_path = inspect_case("phantom", root, root / "fixture")
            case = load_json(case_path)
            reread = np.load(case["measurement"])
            raw = ((60000 * np.exp(-reread)).round() + 100).astype(np.uint16)
            path = root / "real_fixture.tif"
            tifffile.imwrite(path, raw, photometric="minisblack")
            case.update(kind="real", domain="raw_uint16", measurement=str(path),
                        output_grid=grid([20]*3, [1.]*3, [0.]*3))
            save_json(case_path, case)
            cfg = root / "config.json"
            save_json(cfg, {"max_outer": 1, "tv_backend": "numpy"})
            requested = ["prior", "fdk", "tv", "piccs"]
            a = reconstruct(case_path, requested, "all", "all", cfg, root/"all", monitor=False)
            b = reconstruct(case_path, requested, "all", "every5", cfg, root/"every5", monitor=False)
            roi = dict(heart_box_zyx_mm=[[-8]*3,[8]*3], uniform_box_zyx_mm=[[-3]*3,[3]*3],
                       profile_zyx_mm=[[0,0,-4],[0,0,4]], slice_zyx_mm=[0]*3,
                       window_center=.02, window_width=.06)
            with patch("piccs.evaluate._require_main_paper"):  # one round only in this fixture
                out = evaluate_real(a, b, roi, root/"evaluation")
            evaluation = load_json(out)
            self.assertFalse(evaluation["truth_available"])
            self.assertEqual(evaluation["heldout_ids"], [12,13,14,27,28,29])
            independent = [r for r in evaluation["pooled"] if r["partition"] == "heldout"]
            self.assertEqual({r["method"] for r in independent}, set(requested))
            self.assertTrue(all(r["valid"] + r["excluded"] == 6*48*48 for r in independent))
            self.assertTrue((out.parent/"every5"/"cine.gif").is_file())
            manifest = load_json(b / "run.json")
            manifest["products"]["piccs:01"] = manifest["products"]["tv:01"]
            save_json(b / "run.json", manifest)
            with patch("piccs.evaluate._require_main_paper"):
                with self.assertRaisesRegex(ValueError, "mismatched product receipt"):
                    evaluate_real(a, b, roi, root/"invalid")
