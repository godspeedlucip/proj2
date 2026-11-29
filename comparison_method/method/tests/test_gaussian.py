import math
from dataclasses import replace
import unittest

import numpy as np
import torch

from rstar_comparison.gaussian import (
    Detector, PMFSTGRConfig, TGFieldConfig, RadiativeGaussians, VoxelGrid,
    _covariance, _rasterize,
    fit_pmf_stgr, fit_tg_field, gaussian_line_integrals,
)


class PhantomCase:
    def __init__(self):
        self.angles_rad = np.arange(6) * (2 * math.pi / 6)
        self.state_labels = np.array([1, 2, 1, 2, 1, 2])
        self.view_indices = np.arange(6)
        self.phase_labels = (1, 2)
        self.scan_time = np.linspace(0, 1, 6)
        self.phase_time = np.array([0., 0.5] * 3)
        self.output_shape_zyx = (8, 8, 8)
        self.geometry = {
            "volume_spacing_zyx_mm": [1.0, 1.0, 1.0],
            "nDetector_vu": [8, 8], "dDetector_vu_mm": [1.5, 1.5],
            "DSO_mm": 30., "DSD_mm": 45.,
        }
        views = []
        for i in self.view_indices:
            o, d, length = self.rays([i])
            center = torch.tensor([[0.5, 0., -0.6 if i % 2 == 0 else 0.6]])
            views.append(gaussian_line_integrals(o[0], d[0], length[0], center,
                         torch.eye(3)[None] / 1.5**2, torch.tensor([0.075])).reshape(8, 8))
        self.projections = torch.stack(views).numpy()

    def rays(self, view_indices, pixels_vu=None, device="cpu"):
        if pixels_vu is None:
            pixels_vu = np.indices((8, 8)).reshape(2, -1).T
        v, u = torch.as_tensor(pixels_vu, device=device, dtype=torch.float32).T
        a = torch.as_tensor(self.angles_rad[np.asarray(view_indices)], device=device, dtype=torch.float32)
        r = torch.stack((a.cos(), a.sin(), torch.zeros_like(a)), dim=-1)
        e_u = torch.stack((-a.sin(), a.cos(), torch.zeros_like(a)), dim=-1)
        e_v = r.new_tensor([0., 0., 1.])
        origins = (30 * r[:, None]).expand(-1, len(v), -1)
        detector = -15 * r[:, None] + (u[None, :, None] - 3.5) * 1.5 * e_u[:, None]
        detector = detector + (v[None, :, None] - 3.5) * 1.5 * e_v
        direction = detector - origins
        length = direction.norm(dim=-1)
        return origins, direction / length[..., None], length

    def read_views(self, view_indices):
        return self.projections[np.asarray(view_indices)]


class TestGaussianMethods(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.num_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.num_threads)

    def test_exact_radiative_integral_and_gradient(self):
        center = torch.tensor([[0., 0.5, 0.]], requires_grad=True)
        amplitude = torch.tensor([2.], requires_grad=True)
        line = gaussian_line_integrals(
            torch.tensor([[-20., 0., 0.]]), torch.tensor([[1., 0., 0.]]),
            torch.tensor([40.]), center, torch.eye(3)[None], amplitude,
        )
        torch.testing.assert_close(line, torch.tensor([2 * math.sqrt(2 * math.pi) * math.exp(-0.125)]))
        line.backward()
        torch.testing.assert_close(center.grad[0, 1], -line.detach()[0] * 0.5)
        self.assertGreater(amplitude.grad.item(), 0.)

    def test_signed_gaussian_voxelization_and_mass_preserving_clone(self):
        grid = VoxelGrid((7, 7, 7), (7., 7., 7.), (0., 0., 0.))
        cloud = RadiativeGaussians(torch.zeros(1, 3), torch.ones(1, 3), torch.tensor([[-0.2, 0.3]]), signed=True)
        before = cloud.volume(grid)
        self.assertAlmostEqual(before[0, 3, 3, 3].item(), -0.2)
        self.assertAlmostEqual(before[1, 3, 3, 3].item(), 0.3)
        before.sum().backward()
        self.assertTrue(torch.count_nonzero(cloud.density.grad))
        optimizer = torch.optim.Adam(cloud.parameters(), lr=0.01)
        cloud.xyz.grad = torch.ones_like(cloud.xyz)
        cloud.adapt(optimizer, grad_threshold=0, prune_threshold=0, split_scale=2., maximum=2)
        self.assertEqual(len(cloud.xyz), 2)
        torch.testing.assert_close(cloud.volume(grid), before.detach())

    def test_streaming_rasterizer_matches_physical_rays_and_gradients(self):
        case = PhantomCase()
        cloud = RadiativeGaussians(
            torch.tensor([[0.3, -0.5, 0.1], [-0.2, 0.1, 1.1]]),
            torch.tensor([[1.0, 1.1, 0.9], [0.75, 1.2, 0.8]]),
            torch.tensor([0.025, 0.047]), support_sigma=10,
        )
        o, d, length = case.rays([1])
        center, scale, rotation, density = cloud.properties()
        _, precision = _covariance(scale, rotation)
        exact = gaussian_line_integrals(o[0], d[0], length[0], center, precision, density).reshape(8, 8)
        camera = Detector.from_view(case, 1, "cpu")
        actual = _rasterize(cloud, camera)
        torch.testing.assert_close(actual, exact, atol=2e-7, rtol=1e-5)
        variables = (cloud.xyz, cloud.density, cloud.log_scale, cloud.rotation)
        expected_grad = torch.autograd.grad(exact.square().sum(), variables)
        actual_grad = torch.autograd.grad(actual.square().sum(), variables)
        for expected, observed in zip(expected_grad, actual_grad):
            torch.testing.assert_close(observed, expected, atol=2e-7, rtol=2e-5)

    def test_signed_voxel_position_gradient_matches_finite_difference(self):
        grid = VoxelGrid((7, 7, 7), (7., 7., 7.), (1., -2., 3.))
        center = torch.tensor([[3.2, -1.8, 1.3]], dtype=torch.float64)
        size = torch.tensor([[0.8, 1.0, 1.1]], dtype=torch.float64)
        density = torch.tensor([-0.3], dtype=torch.float64)
        sample = lambda cloud: cloud.volume(grid)[3, 3, 4]
        cloud = RadiativeGaussians(center.clone(), size, density, signed=True)
        sample(cloud).backward()
        offset = torch.tensor([[1e-4, 0, 0]], dtype=torch.float64)
        finite_diff = (sample(RadiativeGaussians(center + offset, size, density, signed=True))
                       - sample(RadiativeGaussians(center - offset, size, density, signed=True))) / 2e-4
        torch.testing.assert_close(cloud.xyz.grad[0, 0], finite_diff, atol=1e-9, rtol=2e-8)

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


if __name__ == "__main__":
    unittest.main()

