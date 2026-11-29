import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from rstar_comparison.acquisition import cone_beam_rays, project_volume
from rstar_comparison.wutrans.model import (
    NGJONet,
    UQSA,
    WUTransConfig,
    WUTransPrior,
    WUTransTrainingPair,
    fit_wutrans,
    load_wutrans_checkpoint,
    train_wutrans,
)


class ConeBeamPhantom:
    output_shape_zyx = (5, 7, 7)
    phase_labels = (1, 2)
    state_labels = np.array([1, 2, 1, 2])
    angles_rad = np.array([0, 0.5, 1.2, 1.7], dtype=np.float32)
    row = {"case_id": "evaluate", "animal_id": "held-out"}
    geometry = {
        "DSO": 600.0, "DSD": 1200.0, "nDetector": [9, 11], "dDetector": [2.0, 2.0],
        "shape_zyx": list(output_shape_zyx), "voxel_spacing_zyx_mm": [1.0, 1.0, 1.0],
        "center_zyx_mm": [0.0, 0.0, 0.0], "COR": 0.0, "offDetector": [0, 0],
        "rotDetector": [0, 0, 0],
    }

    def __init__(self):
        self.planning = torch.zeros(self.output_shape_zyx)
        self.planning[1:4, 2:5, 2:5] = 0.018
        current = self.planning.clone()
        current[2:3, 3:4, 4:6] = 0.023
        self.measured = torch.cat([
            project_volume(
                current.roll(i % 2, -2), self.geometry, [angle], backend="pytorch"
            )
            for i, angle in enumerate(self.angles_rad)
        ]).numpy()

    def read_views(self, rows):
        return self.measured[rows]

    def rays(self, rows, pixels_vu=None, device="cpu"):
        return cone_beam_rays(self.geometry, self.angles_rad[rows], pixels_vu, device=device)


class WUTransTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.thread_count = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.thread_count)

    def test_uqsa_transfers_context_between_both_streams_and_handles_padded_windows(self):
        attention = UQSA(4, heads=2, window=3)
        moving = torch.randn(1, 4, 4, 5, 7, requires_grad=True)
        fixed = torch.randn_like(moving, requires_grad=True)
        moving_out, fixed_out = attention(moving, fixed)
        self.assertEqual(moving_out.shape, moving.shape)
        self.assertEqual(fixed_out.shape, fixed.shape)
        (grad_fixed,) = torch.autograd.grad(moving_out.square().mean(), fixed, retain_graph=True)
        (grad_moving,) = torch.autograd.grad(fixed_out.square().mean(), moving)
        self.assertGreater(grad_fixed.abs().sum().item(), 0)
        self.assertGreater(grad_moving.abs().sum().item(), 0)

    def test_ngjo_optimizes_pose_and_mlp_on_measured_phase_rays(self):
        case = ConeBeamPhantom()
        config = WUTransConfig.smoke(ngjo_prior_steps=6, ngjo_projection_steps=5)
        ngjo = NGJONet(case, config, "cpu")
        result = ngjo.fit_phase(case, case.planning, 1, np.random.default_rng(2))
        self.assertEqual(tuple(result.volume_mu_zyx.shape), case.output_shape_zyx)
        self.assertEqual(tuple(result.pose_parameters.shape), (2, 6))
        self.assertTrue(torch.isfinite(result.volume_mu_zyx).all())
        self.assertGreater(result.pose_parameters[:, :3].abs().sum().item(), 0)
        self.assertGreater(result.pose_parameters[:, 3:].abs().sum().item(), 0)
        self.assertGreater(result.field_update_rms, 0)

    def test_full_pipeline_trains_and_infers_with_subject_separation(self):
        case = ConeBeamPhantom()
        config = WUTransConfig.smoke(ngjo_prior_steps=4, ngjo_projection_steps=3)
        template = case.planning.roll(1, -1)
        target = template.roll(1, -2)
        train_pair = WUTransTrainingPair(
            "training", template, target * 0.85, target,
            (template > 0).long(), (target > 0).long(),
        )
        trained = train_wutrans([train_pair], config, "cpu")
        self.assertEqual(set(trained.history[-1]), {"step", "segmentation", "high", "low", "appearance", "fusion", "loss"})
        self.assertTrue(np.isfinite(trained.history[-1]["loss"]))
        with tempfile.TemporaryDirectory() as folder:
            weights = Path(folder) / "wutrans.pth"
            torch.save(trained.checkpoint(), weights)
            trained = load_wutrans_checkpoint(weights, "cpu")
        prior = WUTransPrior(case.planning, "held-out", "independent_prior", (1, 1, 1), (0, 0, 0))
        output = fit_wutrans(case, config, "cpu", prior=prior, trained=trained)
        image = output.render_phase(case, 1)
        self.assertEqual(tuple(image.shape), case.output_shape_zyx)
        self.assertTrue(torch.isfinite(image).all())
        self.assertGreater((image - output.render_phase(case, 2)).abs().max().item(), 1e-7)
        with self.assertRaisesRegex(ValueError, "held-out"):
            fit_wutrans(case, config, "cpu", prior=prior, training_pairs=[
                WUTransTrainingPair("held-out", template, target, target, (template > 0).long(), (target > 0).long())
            ])
        with self.assertRaisesRegex(ValueError, "independent"):
            fit_wutrans(case, config, "cpu", prior=WUTransPrior(case.planning, "held-out", "evaluate"), trained=trained)
