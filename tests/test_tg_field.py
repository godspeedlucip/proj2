from dataclasses import replace
import unittest

import numpy as np
import torch

from projection_test_fixtures import PhantomCase
from rstar_comparison.tg_field import TGFieldConfig, fit_tg_field


class TestTGField(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.num_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.num_threads)

    def test_tg_shared_static_and_time_conditioned_training(self):
        case = PhantomCase()
        fast = replace(TGFieldConfig.fast(), iterations=9, warmup_iterations=3, cgls_iterations=2, asd_pocs_iterations=1)
        model = fit_tg_field(case, fast, "cpu")
        self.assertEqual({record["stage"] for record in model.history}, {"warmup", "dynamic"})
        self.assertLess(model.history[-1]["evaluation_loss"], model.history[0]["evaluation_loss"])
        first, second = model.render_phase(1), model.render_phase(2)
        self.assertEqual(first.shape, case.output_shape_zyx)
        self.assertTrue(np.isfinite(first).all())
        self.assertGreater(np.max(np.abs(first - second)), 1e-6)
        static = fit_tg_field(case, replace(fast, dynamic=False, iterations=5), "cpu")
        np.testing.assert_array_equal(static.render_phase(1), static.render_phase(2))
