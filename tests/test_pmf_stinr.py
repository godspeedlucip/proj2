import unittest

import numpy as np
import torch

from projection_test_fixtures import MovingPhantom
from rstar_comparison.pmf_stinr import PMFSTINRConfig, fit_pmf_stinr


class TestPMFSTINR(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.thread_count = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.thread_count)

    def test_pmf_stinr_fits_time_without_phase_labels_and_renders_phase_outputs(self):
        case = MovingPhantom()
        config = PMFSTINRConfig.smoke(backend="analytic", seed=19, stage_epochs=(12,) * 10)
        phase_labels = case.state_labels
        case.state_labels = None
        fit = fit_pmf_stinr(case, config, "cpu")
        assert [row["stage"] for row in fit.history] == [
            "I-a", "I-b", "II-coarse", "II-middle", "II-fine", "II-refine", "III",
            "IV-a", "IV-b", "V",
        ]
        assert all(row["steps"] > 0 and np.isfinite(row["loss"]) for row in fit.history)
        case.state_labels = phase_labels
        exhale = fit.render_phase(case, "exhale")
        inhale = fit.render_phase(case, "inhale")
        assert exhale.shape == case.output_shape_zyx
        assert torch.isfinite(exhale).all()
        assert (exhale - inhale).abs().max() > 1e-7
        assert fit.motion.control[2].abs().sum() > 0
