"""Regression tests for units, sparse-view FDA, and critic-free inference."""
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import tifffile as tf
import torch

from alignment import RSTARFDA, input_features
from domains import domain_crop, read_phases, sample_domains
from rstar4d.data.intensity import normalized, phase_prior_tensor, physical_mu
from rstar4d.inference.sliding_window import predict_volume
from rstar4d.models.model import create_model, model_from_checkpoint
from study import HCase, simulated_input
from test_joint import synthetic_series
from train import main


class TestDomains(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(23)
        torch.set_num_threads(2)

    def test_one_affine_transform_and_same_inference_stem(self):
        norm = {"offset": .003, "scale": .017}
        rng = np.random.default_rng(123)
        phase = rng.uniform(-.02, .07, (3, 4, 16, 16)).astype("f4")
        prior = phase.mean(0)
        x = phase_prior_tensor(phase, prior, norm)
        np.testing.assert_allclose(physical_mu(x[0].numpy(), norm), phase, atol=1e-8)
        self.assertLess(float(x.min()), 0.)
        self.assertGreater(float(x.max()), 1.)
        raw = np.stack([domain_crop(prior, phase, slice(None), i, "native") for i in range(3)])
        fda = normalized(raw, norm)
        self.assertTrue(torch.equal(fda, x.transpose(0, 1)))
        model = RSTARFDA(create_model(2), 16)
        calls = []
        handle = model.rstar.conv1.register_forward_hook(lambda m, inp, out: calls.append((inp[0], out)))
        critic = model.critic.register_forward_hook(lambda *_: self.fail("critic used at inference"))
        try:
            predict_volume(model.rstar, phase, prior, norm, mode="full", amp=False)
        finally:
            handle.remove()
            critic.remove()
        self.assertEqual(len(calls), 1)
        self.assertTrue(torch.equal(calls[0][0][0], x))
        expected = calls[0][1][0].permute(1, 2, 0, 3, 4).flatten(0, 1)
        torch.testing.assert_close(input_features(model.rstar, fda), expected)
        with self.assertRaises(ValueError):
            normalized(prior, dict(scale=0, offset=0))

    def test_floor_in_mu_keeps_labels_and_files_unchanged(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            synthetic_series(root)
            for file in [root/"h_pair/series/phase_01_reconstruction.tif",
                         root/"h_pair/series/prior_image.tif", root/"gt_direct_no_h/series/phase_01_gt.tif"]:
                v = tf.memmap(file, mode="r+")
                v[12, 16, 16] = -.01
                v.flush()
                del v
            case = HCase(root, "series", "nonnegative")
            sl = (slice(12, 16), slice(16, 32), slice(16, 32))
            norm = {"scale": .02, "offset": .005}
            x, gt, _ = case.batch(sl, norm, "cpu")
            self.assertTrue(torch.all(x[0, :, 0, 0, 0, 0] == .25))
            self.assertAlmostEqual(gt[0, 0, 0, 0, 0, 0].item(), -.25)
            fda = normalized(domain_crop(case.prior, case.phase, sl, 0, case.profile), norm)
            self.assertTrue(torch.equal(fda, x[0, :, 0]))
            self.assertLess(case.prior[sl].min(), 0.)
            self.assertLess(simulated_input(case.phase[0][sl], "native").min(), 0.)
            del case

    def test_target_series_and_checkpoint_resume(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            synthetic_series(root)
            phases = root / "h_pair/series"
            data = ["--scratch", "--device", "cpu", "--source", tmp, "--cases", "series",
                    "--target", str(root/"real.tif"), "--target-fdk", str(phases),
                    "--depth", "4", "--side", "16", "--ncritic", "1"]
            first = root/"first"
            main([*data, "--steps", "1", "--out", str(first)])
            audit = json.loads((first/"intensity_audit.json").read_text())
            self.assertEqual(audit["fda_input"], "phase_prior")
            self.assertFalse(audit["real"][0]["fdk"]["check_units"])
            out = root/"continued"
            main(["--resume", str(first/"aligned.last.pt"), "--steps", "2", "--out", str(out)])
            log = json.loads((out/"aligned.json").read_text())
            for r in log:
                self.assertGreater(r["phase_grad_align_weighted"], 0)
                self.assertGreater(r["grad_align_weighted"], 0)
            state = torch.load(out/"aligned.pt", map_location="cpu", weights_only=True)
            self.assertEqual(state["adaptation"]["fda_input"], "phase_prior")
            self.assertFalse(hasattr(model_from_checkpoint(state), "critic"))
            with self.assertRaises(ValueError):
                read_phases(phases, np.ones((4, 8, 8), dtype="f4"))

    def test_matching_spatial_crops_and_nonzero_phase_gradient(self):
        prior = np.random.default_rng(11).random((48, 56, 56), dtype=np.float32) * .03
        phases = [prior * .7, prior * 1.2, prior * .8]
        args = SimpleNamespace(domain_batch=2, depth=4, side=16, sim_input="native")
        norm = {"offset":0., "scale":.02}
        def draw(both):
            return sample_domains([SimpleNamespace(prior=prior, phase=phases)], [prior],
                                  [phases] if both else [], args, norm, "cpu",
                                  np.random.default_rng(18), np.random.default_rng(19))
        a, b = draw(False), draw(True)
        for prev, current in zip(a, b):
            self.assertTrue(torch.equal(prev, current[:, 1]))
        net = RSTARFDA(create_model(2), 16)
        for pair, paired in [(a, False), (b, True)]:
            sim, real = net.features(*pair)
            grad, = torch.autograd.grad((sim-real).square().mean(), net.rstar.conv1.conv1.weight)
            self.assertEqual(bool(grad[:, 0].count_nonzero()), paired)

    def test_raw_header_conversion_and_mismatched_prior(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            d = root / "cycle1"
            d.mkdir()
            meta = dict(axis_order="ZYX", axis_flips_zyx=[False]*3, resampling="none",
                        source_raw={"dtype":"<i2", "file":"prior.raw"},
                        intensity_conversion={"scale":2e-5, "offset":0., "unit":"mm^-1"},
                        crops={"test":dict(output_shape_zyx=[2,16,16],
                                          raw_bounds_zyx=[[0,2],[10,26],[10,26]])})
            (root/"crop_transform.json").write_text(json.dumps(meta))
            raw = np.full((2,512,512), 1000, dtype="<i2")
            raw.tofile(root/"prior.raw")
            for i in (1,2):
                (raw*i).tofile(d/f"phase_{i:02d}_512X512X2.raw")
            prior = np.full((2,16,16), .02, dtype="f4")
            series = read_phases(d, prior)
            np.testing.assert_allclose(series[1][:], .04)
            del series
            with self.assertRaises(ValueError):
                read_phases(d, prior*1000)


if __name__ == "__main__":
    unittest.main(verbosity=2)
