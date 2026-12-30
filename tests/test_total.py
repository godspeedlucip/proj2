"""Small CPU checks for the encoder-PIDA training and inference paths."""

import unittest

import numpy as np
import torch

from rstar_total.common import loss_fn
from rstar_total.infer import reconstruct
from rstar_total.model import Study


class TotalTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2026)
        self.x = torch.rand(1, 2, 10, 4, 16, 16)
        self.x[:, 1] = self.x[:, 0].mean(1, keepdim=True)

    def test_pida_feeds_both_downsampling_and_skips(self):
        model = Study("SP").train()
        host = model.host
        self.assertFalse(host.stam.sam.training)
        self.assertFalse(host.da.value.training)
        self.assertTrue(host.da.query.training)
        self.assertEqual(list(host.da.da), ["conv1", "conv2", "conv3"])
        self.assertEqual([g["name"] for g in model.optimizer().param_groups], ["rstar", "stam", "pida"])
        events, enhanced, seen = [], {}, {}

        def mark_delta(module, args, delta):
            key, _, residual = args
            events.append("da." + key)
            # A nonzero marker distinguishes the skip from the zero-initialized DA.
            marked = delta + 0.01
            enhanced[key] = (residual + marked).detach()
            return marked

        def observe(name):
            def hook(module, args):
                events.append(name)
                seen[name] = args[0].detach()

            return hook

        host.da.register_forward_hook(mark_delta)
        for name in ("conv2", "conv3", "conv4", "stam", "conv5_2", "conv6_2", "conv7_2"):
            getattr(host, name).register_forward_pre_hook(observe(name))
        pred, parent = model(self.x)
        self.assertIsNone(parent)
        self.assertEqual(
            events,
            [
                "da.conv1",
                "conv2",
                "da.conv2",
                "conv3",
                "da.conv3",
                "conv4",
                "stam",
                "conv5_2",
                "conv6_2",
                "conv7_2",
            ],
        )
        for i in range(1, 4):
            expected = enhanced[f"conv{i}"]
            self.assertTrue(torch.equal(expected, seen[f"conv{i + 1}"]))
            self.assertTrue(torch.equal(expected, seen[f"conv{8 - i}_2"].chunk(2, 1)[1]))
        pred.square().mean().backward()
        self.assertTrue(all(layer.kernel.grad.norm() > 0 for layer in host.da.da.values()))
        self.assertTrue(all(p.grad is None for p in host.stam.sam.parameters()))
        self.assertTrue(all(p.grad is None for p in host.da.value.parameters()))

    def test_marvel_only_updates_six_branches(self):
        model = Study("SPM").eval().train()
        self.assertFalse(any(m.training for m in model.host.modules()))
        self.assertFalse(any(p.requires_grad for p in model.host.parameters()))
        opt = model.optimizer()
        self.assertEqual([g["name"] for g in opt.param_groups], [f"marvel_{i}" for i in range(1, 7)])
        low = torch.rand(11, 12, 16, 16)
        pred, parent = model(self.x, torch.tensor([0.4, 0.5, 0.5]), (8, 12, 20), (96, 64, 64), low)
        self.assertEqual(tuple(pred.shape), (1, 10, 4, 16, 16))
        self.assertTrue(torch.equal(pred, parent))
        self.assertFalse(parent.requires_grad)
        loss, _ = loss_fn(pred, torch.rand_like(pred), torch.ones_like(pred, dtype=torch.bool))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        for group in opt.param_groups:
            self.assertTrue(all(p.grad is not None for p in group["params"]))
            self.assertTrue(any(p.grad.norm() > 0 for p in group["params"]))

    def test_full_volume(self):
        model = Study("SPM").eval()
        cbct = np.random.default_rng(2026).uniform(0, 0.05, (10, 12, 16, 16)).astype("f")
        prior = cbct.mean(0)
        y = reconstruct(model, cbct, prior, (0.4, 0.5, 0.5), tile=(12, 16, 16))
        self.assertEqual(y.shape, cbct.shape)
        self.assertEqual(y.dtype, np.float32)
        self.assertTrue(np.isfinite(y).all())
        with torch.no_grad():
            x = torch.from_numpy(np.stack([cbct, np.broadcast_to(prior, cbct.shape)])) / 0.02
            expected = model.host(x[None])[0, 0] * 0.02
        torch.testing.assert_close(torch.from_numpy(y), expected)


if __name__ == "__main__":
    unittest.main()
