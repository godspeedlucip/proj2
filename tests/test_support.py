import unittest

import numpy as np

from piccs.support import support_scores


class SupportTest(unittest.TestCase):
    def test_rim_residual_does_not_pollute_center_statistic(self):
        measured = np.ones((2, 20, 20))
        predicted = measured.copy()
        predicted[:, :2] *= 2
        scores = support_scores(predicted, measured)
        self.assertEqual(scores['center']['relative'], 0)
        self.assertAlmostEqual(scores['detector_rim']['relative'], (5 / 18)**.5)
