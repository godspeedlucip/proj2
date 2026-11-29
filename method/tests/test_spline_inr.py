import unittest

import torch

from rstar_comparison.shared.spline_inr import SplineMotion, _inverse_displacement, _voxel_grid


class TestSplineINR(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.thread_count = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.thread_count)

    def test_cubic_basis_reproduces_componentwise_constant_displacement(self):
        model = SplineMotion((4, 5, 6))
        with torch.no_grad():
            model.control[0][..., 0] = 0.2
            model.control[1][..., 1] = -0.1
        basis = model.dense((3, 4, 5))
        scores = torch.tensor([[0.5, 4.0, 0.25], [3.0, 2.0, 6.0], [1.0, 2.0, 3.0]])
        field = model.displacement(basis, scores)
        torch.testing.assert_close(field, torch.tensor([0.1, -0.2, 0.0]).expand_as(field))
        field.square().mean().backward()
        assert model.control[0].grad.abs().sum() > 0

    def test_three_inverse_iterations_recover_opposite_translation(self):
        grid = _voxel_grid((3, 4, 5), torch.device("cpu"))
        shift = torch.tensor([0.2, -0.1, 0.07]).expand_as(grid)
        torch.testing.assert_close(_inverse_displacement(grid, shift), -shift)
