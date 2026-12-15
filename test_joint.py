"""End-to-end tests on generated TIFFs. No external checkout or scan is required."""
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import tifffile as tf
import torch

import rstar4d
from alignment import RSTARFDA, critic_step
from rstar4d.models.model import create_model, forward_volume, model_from_checkpoint
from rstar4d.training.checkpoint import load_checkpoint
from study import HERE, PUBLIC, get_network
from train import main


def synthetic_series(root):
    sim = root / "h_pair" / "series"
    gt = root / "gt_direct_no_h" / "series"
    sim.mkdir(parents=True)
    gt.mkdir(parents=True)
    common = dict(case="tiny", series="series", beta=1.)
    views = {str(k+1): [k] for k in range(3)}
    reconstruction = dict(phase_view_indices=views, settings={},
                          prior_noise=dict(contrast=dict(common, sha256="test")))
    truth = dict(common, view_indices=views, settings={}, bundle_sha256="test",
                 max_abs_phase_mean_modulation=0.)
    (sim / "reconstruction_config.json").write_text(json.dumps(reconstruction))
    (gt / "gt_config.json").write_text(json.dumps(truth))
    rng = np.random.default_rng(123)
    shape = (40, 56, 56)
    prior = rng.uniform(.005, .035, size=shape).astype("f4")
    tf.imwrite(sim / "prior_image.tif", prior)
    tf.imwrite(root / "real.tif", prior * np.float32(.75))
    for i in range(1, 4):
        clean = np.roll(prior, i, axis=-1)
        obs = clean + rng.normal(0, .002, size=shape).astype("f4")
        tf.imwrite(sim / f"phase_{i:02d}_reconstruction.tif", obs)
        tf.imwrite(gt / f"phase_{i:02d}_gt.tif", clean)
        tf.imwrite(gt / f"phase_{i:02d}_gt_valid_mask.tif", np.ones(shape, "u1"))


class TestJoint(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(6)

    def test_separate_gradients_and_full_step(self):
        net, _, loss = get_network(PUBLIC, True, "cpu")
        self.assertTrue(Path(rstar4d.__file__).resolve().is_relative_to(HERE))
        model = RSTARFDA(net, side=16)
        opt, opt_d, hook = model.optimizers(1e-4, 1e-4)
        self.assertIsNone(hook)
        self.assertTrue(net.training)
        x = torch.rand(1, 2, 3, 4, 16, 16)
        gt = torch.rand(1, 1, 3, 4, 16, 16)
        valid = torch.ones_like(gt, dtype=torch.bool)
        priors = (torch.rand(2, 4, 16, 16), torch.randn(2, 4, 16, 16))
        before = {k: v.clone() for k, v in net.state_dict().items()}
        d0 = next(model.critic.parameters()).detach().clone()
        critic_step(model.critic, opt_d, *model.features(*priors))
        self.assertFalse(torch.equal(d0, next(model.critic.parameters())))
        self.assertTrue(all(p.grad is None for p in net.parameters()))
        self.assertTrue(all(torch.equal(v, before[k]) for k, v in net.state_dict().items()))
        d1 = {k: v.clone() for k, v in model.critic.state_dict().items()}
        terms = model.objectives((x, gt, valid), loss, priors, .01)
        torch.testing.assert_close(terms["total"], terms["recon"] + .01 * terms["align"])
        da, = torch.autograd.grad(terms["align"], net.conv1.conv1.weight, retain_graph=True)
        self.assertEqual(da[:, 0].count_nonzero(), 0)
        self.assertGreater(da[:, 1].abs().sum().item(), 0.)
        terms["total"].backward()
        opt.step()
        self.assertTrue(all(p.grad is None for p in model.critic.parameters()))
        self.assertTrue(all(torch.equal(v, d1[k]) for k, v in model.critic.state_dict().items()))
        for name in ("conv1_2.conv3.weight", "conv4.conv1.weight", "conv8.conv.conv1.weight"):
            self.assertFalse(torch.equal(before[name], net.state_dict()[name]), name)
        for i in (0, 1):
            self.assertFalse(torch.equal(before["conv1.conv1.weight"][:, i], net.conv1.conv1.weight[:, i]))
        with torch.no_grad():
            torch.testing.assert_close(model(x), forward_volume(net, x))

    def test_scratch_resume_export_and_control(self):
        with TemporaryDirectory() as temp, redirect_stdout(io.StringIO()):
            root = Path(temp)
            synthetic_series(root)
            opts = ["--device", "cpu", "--source", temp, "--cases", "series", "--target",
                    str(root / "real.tif"), "--ncritic", "1", "--side", "16", "--depth", "4"]
            def train_to(folder, steps, args):
                out = root / folder
                main([*args, "--steps", str(steps), "--out", str(out)])
                return out
            whole = train_to("whole", 2, ["--scratch", *opts])
            self.assertFalse((whole / "supervised.pt").exists())
            half = train_to("one", 1, ["--scratch", *opts])
            continuation = train_to("resumed", 2, ["--resume", str(half / "aligned.last.pt")])
            def state(folder):
                return torch.load(folder / "aligned.last.pt", map_location="cpu", weights_only=True)
            a, b = state(whole), state(continuation)
            self.assertEqual(a["step"], 2)
            self.assertEqual(a["history"][1]["zyx"], b["history"][1]["zyx"])
            for path in ("critic", "optimizer", "critic_optimizer"):
                torch.testing.assert_close(a[path], b[path], rtol=1e-5, atol=1e-7)
            torch.testing.assert_close(a["weights"].pop("state_dict"), b["weights"].pop("state_dict"),
                                       rtol=1e-5, atol=1e-7)
            self.assertEqual(a["weights"], b["weights"])
            export = load_checkpoint(whole / "aligned.pt", require_training=False)
            self.assertEqual(export["adaptation"]["scope"], "full")
            self.assertNotIn("critic", export)
            model = model_from_checkpoint(export)
            self.assertTrue(all(not k.startswith("critic") for k in export["state_dict"]))
            with torch.no_grad():
                x = torch.rand(1, 2, 11, 4, 16, 16)
                self.assertEqual(forward_volume(model, x).shape, (1, 1, 11, 4, 16, 16))
            paired = train_to("paired", 1, [*opts, "--checkpoint", str(whole / "aligned.pt"),
                                           "--mode", "paired", "--scope", "prior-only"])
            for tag in ("supervised", "aligned"):
                ck = load_checkpoint(paired / (tag + ".pt"), require_training=False)
                self.assertEqual(ck["adaptation"]["changed"], ["conv1.conv1.weight"])
                self.assertTrue(torch.equal(ck["state_dict"]["conv1.conv1.weight"][:, 0],
                                            export["state_dict"]["conv1.conv1.weight"][:, 0]))

    def test_stam_and_pida_training(self):
        net = create_model(2, "pig_ordered_v1", stam={"mode": "joint"},
                           pida_da={"enabled": True, "version": 1, "train_policy": "stam"})
        model = RSTARFDA(net, 16)
        model.optimizers(1e-4, 1e-4)
        self.assertFalse(any(p.requires_grad for p in net.stam.sam.parameters()))
        self.assertTrue(any(p.requires_grad for p in net.pida_da.parameters()))
        x = torch.randn(1, 2, 3, 2, 16, 16)
        target = torch.zeros_like(x[:, :1])
        priors = (x[:, 1, 0], x[:, 1, 1])
        model.objectives((x, target, torch.ones_like(target)), {"kind": "l1"}, priors, .01)["total"].backward()
        self.assertIsNotNone(net.conv8.conv.conv1.weight.grad)
        self.assertTrue(any(p.grad is not None for p in net.pida_da.parameters()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
