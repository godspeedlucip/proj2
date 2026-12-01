import unittest
from types import SimpleNamespace

import numpy as np

from piccs.cases import grid
from piccs.evaluate import aggregate_residuals, image_metrics, region_mask, sample_noise
from piccs.reference import calibrated_volume


class EvaluationTest(unittest.TestCase):
    def test_reference_range_uses_full_valid_domain(self):
        target, pred = np.array([0., 1., 4.]), np.array([0., 3., 4.])
        result = image_metrics(pred, target, np.ones(3, bool), np.array([0, 1, 0], bool))
        self.assertEqual((result["mae"], result["rmse"], result["rrmse_percent"]), (2., 2., 50.))
        self.assertEqual(image_metrics(pred, target, np.ones(3, bool),
                                       np.zeros(3, bool))["reason"], "empty_roi")
        constant = image_metrics(pred, np.ones(3), np.ones(3, bool))
        self.assertIsNone(constant["rrmse_percent"])
        self.assertEqual(constant["reason"], "constant_reference")
        self.assertAlmostEqual(sample_noise(np.array([1., 2., 3.]), np.ones(3, bool)), 1.)

    def test_residual_pooling_not_mean_of_phase_ratios(self):
        rows = [dict(sse=1., signal_sq=1., valid=10, excluded=1),
                dict(sse=0., signal_sq=8., valid=20, excluded=2)]
        result = aggregate_residuals(rows)
        self.assertAlmostEqual(result["relative"], 1/3)
        self.assertEqual((result["valid"], result["excluded"]), (30, 3))

    def test_roi_uses_physical_voxel_centers(self):
        g = grid([3, 3, 3], [2., 1., 3.], [4., -1., 2.])
        mask = region_mask(g, [[4., -1., 2.], [6., -1., 2.]])
        self.assertEqual(mask.sum(), 2)
        self.assertTrue(mask[1, 1, 1])
        self.assertTrue(mask[2, 1, 1])

    def test_independent_pre_projection_calibration(self):
        image = SimpleNamespace(dataobj=np.asarray([[[-1000., 0., 1000.]]], dtype=np.float32))
        cal = dict(polynomial_coefficients=[2., 0.], air_threshold=.01, air_value=.008)
        np.testing.assert_allclose(calibrated_volume(image, cal)[0, 0], [.008, .04, .08], rtol=1e-6)
