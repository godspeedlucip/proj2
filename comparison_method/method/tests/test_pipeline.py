import unittest

import numpy as np
import torch

from rstar_comparison.core import image_loss, pad_plane, reconstruct_plane
from rstar_comparison.train import step_learning_rate


class Identity(torch.nn.Module):
    def forward(self, image, prior):
        return image


class SharedPipelineTests(unittest.TestCase):
    def test_tiled_prediction_preserves_every_phase_and_odd_extent(self):
        phases = np.arange(11 * 23 * 35, dtype=np.float32).reshape(11, 23, 35)
        prior = np.zeros((23, 35), dtype=np.float32)
        got = reconstruct_plane(Identity(), phases, prior, 16, 8, "cpu", phase_batch=3)
        self.assertEqual(got.shape, phases.shape)
        np.testing.assert_allclose(got, phases, rtol=1e-6, atol=1e-5)

    def test_padding_does_not_create_new_valid_pixels(self):
        mask = np.ones((2, 7, 5), dtype=bool)
        padded = pad_plane(mask, 8, mask=True)
        self.assertEqual(padded.shape, (2, 8, 8))
        self.assertEqual(int(padded.sum()), 2 * 7 * 5)
        self.assertFalse(padded[..., 7, :].any())

    def test_mbst_loss_excludes_invalid_pixels(self):
        estimate = torch.tensor([[[[2.0, 10000.0]]]], requires_grad=True)
        target = torch.zeros_like(estimate)
        valid = torch.tensor([[[[True, False]]]])
        loss = image_loss("mbst", estimate, target, valid, {"normalization": {"scale": 1.0, "offset": 0.0}})
        loss.backward()
        self.assertEqual(loss.item(), 2.0)
        torch.testing.assert_close(estimate.grad, valid.float())

    def test_stam_pixel_losses_use_physical_hu(self):
        estimate = torch.full((1, 1, 1, 1), 1.2)
        target = torch.ones_like(estimate)
        contract = {
            "normalization": {"scale": 0.02, "offset": 0.0},
            "intensity_domain": "mu",
            "mu_water": 0.02,
        }
        got = image_loss("stam", estimate, target, torch.ones_like(estimate, dtype=torch.bool), contract)
        self.assertAlmostEqual(got.item(), 400.0, places=3)

    def test_learning_rate_halves_after_complete_interval(self):
        self.assertEqual(step_learning_rate(1e-4, 20, 20), 1e-4)
        self.assertEqual(step_learning_rate(1e-4, 20, 21), 5e-5)
        self.assertEqual(step_learning_rate(1e-4, 20, 41), 2.5e-5)
        self.assertEqual(step_learning_rate(1e-4, None, 1000), 1e-4)

    def test_stam_perfect_reconstruction_and_invalid_gradient(self):
        estimate = torch.full((1, 10, 20, 20), 0.4)
        target = estimate.clone()
        valid = torch.ones_like(estimate, dtype=torch.bool)
        valid[..., -1] = False
        estimate[..., -1] = 500
        estimate.requires_grad_()
        loss = image_loss("stam", estimate, target, valid, {"normalization": {"scale": 0.02, "offset": 0.0}, "intensity_domain": "mu", "mu_water": 0.02})
        loss.backward()
        self.assertAlmostEqual(loss.item(), 0.0, places=5)
        self.assertTrue(torch.isfinite(estimate.grad).all())
        self.assertEqual(estimate.grad[..., -1].count_nonzero().item(), 0)


if __name__ == "__main__":
    unittest.main()

