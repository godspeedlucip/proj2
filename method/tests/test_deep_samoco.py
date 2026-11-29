"""Deep SAMoCo motion, residual correction and projection workflow tests."""
import unittest
import numpy as np
import torch

from rstar_comparison.deep_samoco import DeepSAMoCo, SAMoCoConfig, motion_warp


class MockPhysics:
    def iter_views(self, rows):
        for row in rows:
            yield int(row), torch.full((4, 8, 8), float(row)), torch.full((4, 8, 8), float(row + 1))

    def view(self, index):
        return torch.full((4, 8, 8), float(index)), torch.full((4, 8, 8), float(index + 1))


class DeepSAMoCoTests(unittest.TestCase):
    def test_inverse_warp_convention_in_millimetres(self):
        volume = torch.arange(20.0).reshape(1, 1, 2, 2, 5)
        dvf = torch.zeros(1, 3, 2, 2, 5)
        dvf[:, 2] = 2
        actual = motion_warp(volume, dvf, (2, 2, 2))
        torch.testing.assert_close(actual[..., :4], volume[..., 1:])
        torch.testing.assert_close(actual[..., -1], torch.zeros_like(actual[..., -1]), atol=1e-5, rtol=0)

    def test_sar_is_warped_and_summed_over_acquired_views(self):
        model = DeepSAMoCo(SAMoCoConfig.smoke()).eval()
        # Zero final layers mean zero DVF and no residual correction.
        physics = MockPhysics()
        with torch.no_grad():
            restored = model.reconstruct(physics, 1, [0, 1, 2], (1, 1, 1), use_rac=True)
        torch.testing.assert_close(restored, torch.full_like(restored, 6.0))

    def test_dvf_supervision_and_rac_have_separate_trainable_networks(self):
        model = DeepSAMoCo(SAMoCoConfig.smoke())
        source = torch.randn(1, 1, 5, 7, 9)
        reference = torch.randn_like(source)
        dvf = model.estimate_dvf(source, reference)
        self.assertEqual(tuple(dvf.shape), (1, 3, 5, 7, 9))
        (dvf - 1).square().mean().backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.motion.parameters()))
        self.assertFalse(any(p.grad is not None for p in model.rac.parameters()))
        (model.correct(source) - reference).square().mean().backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.rac.parameters()))

