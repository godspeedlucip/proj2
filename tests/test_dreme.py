import unittest

import numpy as np
import torch
from torch import nn

from projection_test_fixtures import MovingPhantom
from rstar_comparison.dreme import DREMEConfig, fit_dreme
from rstar_comparison.dreme.model import _augment_scores


class TestDREME(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.thread_count = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.thread_count)

    def test_motion_augmentation_draws_correlated_and_per_component_factors(self):
        rng = np.random.default_rng(15)
        scores = torch.ones(4, 3, 3)
        angle_only = _augment_scores(scores, rng, deform=False)
        moved = _augment_scores(scores, rng, deform=True)
        torch.testing.assert_close(angle_only, scores)
        assert torch.all((0.6 * 0.8 <= moved) & (moved <= 2.0 * 1.2))
        assert torch.all(moved.amax((1, 2)) / moved.amin((1, 2)) <= 1.2 / 0.8)
        assert moved.std() > 0

    def test_dreme_fits_with_angle_and_deformation_augmentation_and_single_frame_inference(self):
        case = MovingPhantom()
        config = DREMEConfig.smoke(backend="analytic", seed=19)
        phase_labels = case.state_labels
        case.state_labels = None
        fit = fit_dreme(case, config, "cpu")
        assert [row["stage"] for row in fit.history] == [
            "I-a", "I-b", "I-c", "II-a", "II-b", "II-c", "II-d",
        ]
        assert set(fit.history[2]["terms"]) == {
            "projection", "tv", "mbc", "zero_mean", "self_consistency"
        }
        assert set(fit.history[-1]["terms"]) == {"augmentation"}
        assert all(row["steps"] > 0 and np.isfinite(row["loss"]) for row in fit.history)
        assert case.augmented_angles
        assert not np.isin(case.augmented_angles, case.angles_rad).any()
        assert len([layer for layer in fit.encoder.modules() if isinstance(layer, nn.Conv2d)]) == 6
        frame = fit.render_projection(case.read_views([1])[0])
        assert frame.shape == case.output_shape_zyx
        assert torch.isfinite(frame).all()
        new_angle = [0.371]
        novel_projection = case.project_angles(frame, new_angle, backend="analytic")[0]
        assert torch.isfinite(fit.render_projection(novel_projection)).all()
        case.state_labels = phase_labels
        assert fit.render_phase(case, "exhale").shape == frame.shape
        assert fit.motion.control[2].abs().sum() > 0
