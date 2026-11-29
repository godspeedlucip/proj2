import unittest

import torch

from rstar_comparison.mbst import MBST


class MBSTTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        original_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        cls.addClassCleanup(torch.set_num_threads, original_threads)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            cls.model = MBST()

    def test_preserves_shape_after_four_paper_stages(self):
        shapes = []
        hooks = [
            stage.register_forward_hook(
                lambda _module, _inputs, output: shapes.append(tuple(output.shape))
            )
            for stage in self.model.stages
        ]
        self.model.eval()
        try:
            with torch.inference_mode():
                result = self.model(torch.rand(1, 2, 64, 64))
        finally:
            for hook in hooks:
                hook.remove()
        self.assertEqual(result.shape, (1, 2, 64, 64))
        self.assertEqual(
            shapes, [(2, 64, 64, 60), (2, 32, 32, 120), (2, 16, 16, 240), (2, 8, 8, 480)]
        )

    def test_crops_upsampled_odd_spatial_dimensions(self):
        self.model.eval()
        with torch.inference_mode():
            result = self.model(torch.rand(2, 3, 17, 25))
        self.assertEqual(result.shape, (2, 3, 17, 25))

    def _attention_input(self, training):
        self.model.train(training)
        layer = self.model.stages[0].layers[0]
        captured = {}
        norm_hook = layer.norm1.register_forward_hook(
            lambda _module, _inputs, output: captured.update(normalized=output)
        )
        attn_hook = layer.attn.register_forward_pre_hook(
            lambda _module, inputs: captured.update(attention=inputs[0])
        )
        try:
            with torch.inference_mode():
                self.model(torch.rand(2, 1, 8, 8))
        finally:
            norm_hook.remove()
            attn_hook.remove()
        return layer.mask_token, captured["normalized"], captured["attention"]

    def test_training_replaces_quarter_of_normalized_tokens_in_each_image(self):
        mask_token, normalized, attention = self._attention_input(training=True)
        torch.testing.assert_close(mask_token, torch.zeros(60))
        replaced = (attention != normalized).any(dim=-1)
        self.assertEqual(replaced.sum(dim=(1, 2)).tolist(), [16, 16])
        torch.testing.assert_close(attention[replaced], mask_token.expand(32, -1))

    def test_evaluation_passes_normalized_tokens_to_attention_unchanged(self):
        _, normalized, attention = self._attention_input(training=False)
        torch.testing.assert_close(attention, normalized, rtol=0, atol=0)

    def test_phases_match_independent_slice_inference(self):
        cbct = torch.rand(1, 3, 16, 24)
        self.model.eval()
        with torch.inference_mode():
            combined = self.model(cbct, prior=torch.rand_like(cbct))
            individual = torch.cat(
                [self.model(cbct[:, phase : phase + 1]) for phase in range(3)], dim=1
            )
        torch.testing.assert_close(combined, individual, rtol=1e-4, atol=2e-6)

    def test_backward_reaches_mask_tokens_and_image_reconstruction(self):
        self.model.train()
        self.model.zero_grad(set_to_none=True)
        self.addCleanup(self.model.zero_grad, set_to_none=True)
        self.model(torch.rand(1, 1, 16, 24)).square().mean().backward()
        for parameter in (
            self.model.embedding.weight,
            self.model.stages[0].layers[0].mask_token,
            self.model.stages[-1].layers[-1].mask_token,
            self.model.upsample[-1].weight,
        ):
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
