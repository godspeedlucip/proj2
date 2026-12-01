import unittest

import numpy as np

from piccs.solver import SolverConfig, piccs_value_grad, sart_sweep, solve_phase
from piccs.tv import tv_value_grad
from piccs.operators import available_cuda, TigreOperators
from tests.test_geometry import geometry_case


class MatrixOps:
    def __init__(self, a):
        self.a = np.asarray(a, float)

    def forward(self, x, ids):
        return self.a[ids] @ x.ravel()

    def backproject(self, rays, ids):
        return self.a[ids].T @ rays


class SolverTest(unittest.TestCase):
    def test_sart_single_ray_and_invisible_voxel(self):
        ops = MatrixOps([[1, 2, 0]])
        x = sart_sweep(np.array([0., 0., 7.]), np.array([3.]), ops, [0], 1)
        np.testing.assert_allclose(x, [1, 1, 7])
        np.testing.assert_allclose(ops.forward(x, [0]), [3])

    def test_tv_physical_units_gradient_and_boundary(self):
        x = np.array([[[0., 2., 0.]]])
        e = 0.1
        val, grad = tv_value_grad(x, (5., 3., 2.), e)
        self.assertAlmostEqual(val, 2 * (np.sqrt(1 + e**2) - e), places=12)
        np.testing.assert_allclose(grad, np.array([[[-.5, 1., -.5]]]) / np.sqrt(1 + e**2))
        zero, gzero = tv_value_grad(np.full((3, 5, 4), 4.2), (1.2, 2.1, .5), e)
        self.assertEqual(zero, 0)
        np.testing.assert_array_equal(gzero, 0)
        rng = np.random.default_rng(4)
        x, d = rng.normal(size=(5, 7, 4)), rng.normal(size=(5, 7, 4))
        spacing = (1.5, 2.2, .6)
        baseline, g = tv_value_grad(x, spacing, e)
        for slab in (1, 2, 8):
            value, gg = tv_value_grad(x, spacing, e, slab=slab)
            self.assertAlmostEqual(baseline, value, places=11)
            np.testing.assert_allclose(gg, g, atol=1e-13)
        h = 1e-6
        expected = (tv_value_grad(x + h*d, spacing, e)[0]
                    - tv_value_grad(x - h*d, spacing, e)[0]) / (2*h)
        self.assertLess(abs(np.sum(g*d) / expected - 1.), 1e-4)

    def test_regularizer_endpoints(self):
        x = np.arange(27, dtype=float).reshape(3, 3, 3) / 16
        prior = x * .6 - .55
        spacing = (2, 3, .5)
        for alpha, ref in [(0, x), (1, x-prior)]:
            value, grad = piccs_value_grad(x, prior, spacing, 1e-6, alpha)
            expected, g = tv_value_grad(ref, spacing, 1e-6)
            self.assertEqual(value, expected)
            np.testing.assert_array_equal(grad, g)

    def test_full_round_steps_and_zero_sart_fallback(self):
        prior = np.array([[[0.1, 0.6, -0.3]]])
        ops = MatrixOps([[1, 1, 1]])
        target = ops.forward(prior, [0])
        x, log = solve_phase(target, [0], ops, prior, (1., 1., 1.),
                             SolverConfig(alpha=0, max_outer=1, tv_backend="numpy"))
        self.assertEqual(len(log["iterations"][0]["tv_steps"]), 20)
        self.assertGreater(log["iterations"][0]["tv_steps"][0]["step"], 0)
        self.assertLess(tv_value_grad(x, (1.,1.,1.), 1e-6)[0],
                        tv_value_grad(prior, (1.,1.,1.), 1e-6)[0])
        for step in log["iterations"][0]["tv_steps"]:
            self.assertLessEqual(step["objective_after"], step["objective_before"])
        np.testing.assert_array_equal(prior, [[[.1, .6, -.3]]])

    def test_zero_gradient_and_explicit_convergence(self):
        p = np.ones((1, 1, 2))
        v, h = solve_phase(np.array([2.]), [0], MatrixOps([[1, 1]]), p, (1.,1.,1.),
                           SolverConfig(max_outer=8, tv_backend="numpy"))
        np.testing.assert_array_equal(v, p)
        self.assertEqual(h["termination"], "relative_change")
        self.assertEqual(len(h["iterations"]), 3)
        self.assertTrue(all(s["step"] == 0 for s in h["iterations"][0]["tv_steps"]))

    @unittest.skipUnless(available_cuda(), "TIGRE CUDA unavailable")
    def test_tigre_controlled_residual_and_dot_products(self):
        c = geometry_case()
        ops = TigreOperators(c, c["fit_grid"])
        x = np.ones(c["fit_grid"]["shape"], np.float32) * .5
        for i in range(2):
            y = ops.forward(x, [i])
            v = np.ones_like(y)
            lhs = np.sum(y*v, dtype=np.float64)
            rhs = np.sum(x*ops.backproject(v, [i]), dtype=np.float64)
            self.assertLess(abs(lhs-rhs) / abs(lhs), .15)
            init = np.zeros_like(x)
            update = sart_sweep(init, y, ops, [i], 1.)
            self.assertLess(np.linalg.norm(ops.forward(update, [i]) - y), .01 * np.linalg.norm(y))


    def test_outer_checkpoint_restarts_from_exact_state(self):
        p = np.array([[[.1, .45, .8]]])
        ops = MatrixOps([[1, 1, 0], [0, .5, 2]])
        ids, y = [0, 1], np.array([2., 1.])
        cfg = SolverConfig(max_outer=4, tv_inner=2, tv_backend="numpy")
        checkpoints = []
        a, ha = solve_phase(y, ids, ops, p, (1.,2.,.5), cfg,
                            on_checkpoint=lambda x, h, n: checkpoints.append((x.copy(), list(h), n)))
        self.assertEqual(len(checkpoints), 4)
        b, hb = solve_phase(y, ids, ops, p, (1.,2.,.5), cfg, resume=checkpoints[1])
        np.testing.assert_array_equal(a, b)
        self.assertEqual(ha["termination"], hb["termination"])
        self.assertEqual([i["outer"] for i in hb["iterations"]], [1,2,3,4])

    def test_cuda_tv_matches_cpu(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch unavailable")
        if not torch.cuda.is_available():
            self.skipTest("PyTorch CUDA unavailable")
        from piccs.solver import tv_descent
        rng = np.random.default_rng(77)
        a = rng.normal(size=(9, 11, 7)).astype("float32")
        b = rng.normal(size=a.shape).astype("float32")
        sp = (1.4, .7, 2.5)
        ac, bc = (torch.as_tensor(x, device="cuda") for x in (a, b))
        va, ga = tv_value_grad(a, sp, 1e-6, slab=3)
        vb, gb = tv_value_grad(ac, sp, 1e-6, slab=3)
        self.assertAlmostEqual(va, vb, delta=2e-5)
        np.testing.assert_allclose(ga, gb.cpu().numpy(), atol=2e-6)
        cfg = SolverConfig(tv_inner=1, tv_slab=4)
        ya, _ = tv_descent(a, b, sp, cfg, 1.)
        yb, _ = tv_descent(ac, bc, sp, cfg, 1.)
        np.testing.assert_allclose(ya, yb.cpu().numpy(), atol=2e-6)
