from dataclasses import replace
import unittest

import numpy as np
import torch

from projection_test_fixtures import PhantomCase
from rstar_comparison.pmf_stgr import PMFSTGRConfig, fit_pmf_stgr


class TestPMFSTGR(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.num_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.num_threads)

    def test_pmf_progressive_training_and_projection_specific_deformation(self):
        case = PhantomCase()
        fast = replace(PMFSTGRConfig.fast(), stage_iterations=(5, 3, 3))
        model = fit_pmf_stgr(case, fast, "cpu")
        self.assertEqual({record["stage"] for record in model.history}, {"reference", "coarse", "fine"})
        self.assertEqual(len(model.motion_clouds), 9)
        self.assertLess(model.history[5]["evaluation_loss"], model.history[0]["evaluation_loss"])
        volume = model.render_phase(1)
        first = model.render_view(0)
        second = model.render_view(1)
        self.assertEqual(volume.shape, case.output_shape_zyx)
        self.assertTrue(np.isfinite(volume).all())
        self.assertGreater(np.max(np.abs(first - second)), 1e-8)
        dvf = model.render_dvf(0)
        self.assertEqual(dvf.shape, (3, *case.output_shape_zyx))
        self.assertTrue(np.isfinite(dvf).all())
        self.assertGreater(np.max(np.abs(dvf)), 1e-8)
