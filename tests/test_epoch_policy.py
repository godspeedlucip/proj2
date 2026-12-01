import math
import unittest

from rstar_marvel.epoch_policy import epoch_sample, poly_lr, loss_converged


class EpochPolicyTest(unittest.TestCase):
    def test_independent_random_ten_percent(self):
        train, val = list(range(44)), list(range(6))
        sampled = [epoch_sample(train, .1, 2026, ep, 'train') for ep in range(1, 11)]
        self.assertTrue(all(len(x) == math.ceil(len(train) * .1) and len(set(x)) == len(x) for x in sampled))
        self.assertGreater(len({tuple(sorted(x)) for x in sampled}), 1)
        self.assertEqual(sampled[0], epoch_sample(train, .1, 2026, 1, 'train'))
        self.assertEqual(len(epoch_sample(val, .1, 2026, 1, 'val')), 1)
        self.assertEqual(epoch_sample(train, 1., 2026, 1, 'train').__len__(), 44)

    def test_poly_lr(self):
        self.assertAlmostEqual(poly_lr(1e-4, 0, 1000), 1e-4)
        self.assertAlmostEqual(poly_lr(1e-4, 500, 1000), 1e-4 * .5 ** .9)
        self.assertEqual(poly_lr(1e-4, 1000, 1000), 0.)
        with self.assertRaises(ValueError):
            poly_lr(1e-4, 1001, 1000)

    def test_convergence_checks_both_losses_and_minimum(self):
        flat = [{'train_loss': 1., 'validation_loss': 2.}] * 60
        self.assertFalse(loss_converged(flat[:59], minimum=60, window=20, relative=.01))
        self.assertTrue(loss_converged(flat, minimum=60, window=20, relative=.01))
        trending = [{'train_loss': 1. - i / 100., 'validation_loss': 2.} for i in range(60)]
        self.assertFalse(loss_converged(trending, minimum=60, window=20, relative=.01))
        diverging = [{'train_loss': 1., 'validation_loss': 2. + i / 100.} for i in range(60)]
        self.assertFalse(loss_converged(diverging, minimum=60, window=20, relative=.01))
