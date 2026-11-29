import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from rstar_comparison.stam import STAM


class STAMTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(min(previous_threads, 2))
        cls.addClassCleanup(torch.set_num_threads, previous_threads)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(29)
            cls.model = STAM()

    @classmethod
    def tearDownClass(cls):
        del cls.model

    def test_preserves_phase_count_and_odd_spatial_shape(self):
        self.model.eval()
        with torch.no_grad():
            for batch, phases, height, width in ((1, 10, 31, 25), (2, 11, 19, 23), (1, 1, 7, 9)):
                with self.subTest(batch=batch, phases=phases):
                    image = torch.rand(batch, phases, height, width)
                    output = self.model(image, torch.rand(batch, 1, height, width))
                    self.assertEqual(output.shape, image.shape)
                    self.assertTrue(torch.isfinite(output).all())

    def test_shared_frozen_attention_processes_space_and_time(self):
        self.model.eval()
        observed_shapes = [[] for _ in self.model.blocks]
        self.assertEqual(len(observed_shapes), 12)
        handles = []
        for block, shapes in zip(self.model.blocks, observed_shapes):
            handles.append(block.sam.attn.register_forward_pre_hook(
                lambda module, args, shapes=shapes: shapes.append(tuple(args[0].shape))
            ))
            self.assertFalse(any(parameter.requires_grad for parameter in block.sam.parameters()))
        try:
            with torch.no_grad():
                self.model(torch.rand(1, 10, 32, 32), torch.rand(1, 1, 32, 32))
        finally:
            for handle in handles:
                handle.remove()
        self.assertEqual(observed_shapes, [[(10, 2, 2, 768), (4, 10, 1, 768)]] * 12)

    def test_gradients_reach_adapters_prior_and_other_phases(self):
        self.model.train()
        self.model.zero_grad(set_to_none=True)
        image = torch.rand(1, 10, 31, 25, requires_grad=True)
        prior = torch.rand(1, 1, 31, 25, requires_grad=True)
        self.model(image, prior)[:, 0].square().mean().backward()

        self.assertGreater(image.grad[:, -1].abs().max().item(), 0)
        self.assertGreater(prior.grad.abs().max().item(), 0)
        for block in self.model.blocks:
            for adapter in (block.spatial_adapter, block.temporal_adapter, block.integration_adapter):
                for parameter in adapter.parameters():
                    self.assertIsNotNone(parameter.grad)
                    self.assertTrue(torch.isfinite(parameter.grad).all())
                    self.assertGreater(parameter.grad.abs().max().item(), 0)
            self.assertTrue(all(parameter.grad is None for parameter in block.sam.parameters()))
        self.assertIsNone(self.model.embedding.patch_embed.weight.grad)
        self.assertIsNone(self.model.embedding.pos_embed.grad)

    def test_rejects_misaligned_prior(self):
        with self.assertRaisesRegex(ValueError, "prior"):
            self.model(torch.zeros(1, 10, 23, 19), torch.zeros(1, 1, 19, 23))

    def test_rejects_incomplete_checkpoint_before_modifying_weights(self):
        initial_bias = self.model.embedding.patch_embed.bias.detach().clone()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "incomplete.pth"
            torch.save({"image_encoder.patch_embed.proj.bias": torch.ones(768)}, path)
            with self.assertRaisesRegex(ValueError, "missing"):
                self.model.load_sam(path)
        torch.testing.assert_close(self.model.embedding.patch_embed.bias, initial_bias)

    @unittest.skipUnless(os.environ.get("STAM_SAM_CHECKPOINT"), "set STAM_SAM_CHECKPOINT to a SAM ViT-B checkpoint")
    def test_loads_meta_sam_vit_b_checkpoint(self):
        path = Path(os.environ["STAM_SAM_CHECKPOINT"])
        self.model.load_sam(path)
        state = torch.load(path, map_location="cpu", weights_only=True)
        torch.testing.assert_close(self.model.embedding.pos_embed, state["image_encoder.pos_embed"])
        torch.testing.assert_close(
            self.model.embedding.patch_embed.weight, state["image_encoder.patch_embed.proj.weight"]
        )
        for index, block in enumerate(self.model.blocks):
            torch.testing.assert_close(
                block.sam.attn.qkv.weight, state[f"image_encoder.blocks.{index}.attn.qkv.weight"]
            )
        self.model.eval()
        with torch.no_grad():
            corrected = self.model(torch.rand(1, 11, 17, 19), torch.rand(1, 1, 17, 19))
        self.assertTrue(torch.isfinite(corrected).all())


if __name__ == "__main__":
    unittest.main()
