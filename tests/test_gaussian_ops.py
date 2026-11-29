import math
import unittest

import torch

from projection_test_fixtures import PhantomCase
from rstar_comparison.shared.gaussian_ops import (
    Detector, RadiativeGaussians, VoxelGrid, _covariance, _rasterize, gaussian_line_integrals,
)


class TestGaussianOperators(unittest.TestCase):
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
