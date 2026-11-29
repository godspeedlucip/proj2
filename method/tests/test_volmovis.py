import unittest

import numpy as np
import torch

from rstar_comparison.volmovis.model import (
    VolMoVis,
    VolMoVisConfig,
    fit_volmovis,
    projection_loss,
    sample_rays,
)


class ProjectionStub:
    output_shape_zyx = (3, 4, 5)
    geometry = {
        "shape_zyx": output_shape_zyx,
        "center_zyx_mm": (0.0, 1.0, 2.0),
        "voxel_spacing_zyx_mm": (1.0, 1.0, 2.0),
        "nDetector": (4, 5),
    }
    angles_rad = np.array([0.1, 0.8, 1.3, 1.9], dtype=np.float32)
    state_labels = np.array([5, 9, 5, 9], dtype=np.int64)
    phase_labels = (5, 9)
    phase_time = np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float32)

    def __init__(self):
        self.reads = []
        self.patches = []

    def read_views(self, rows):
        self.reads.append(tuple(rows))
        ramp = np.arange(20, dtype=np.float32).reshape(4, 5) / 100.0 + 0.14
        return np.stack([ramp + 0.05 * self.phase_time[row] for row in rows])

    def rays(self, rows, pixels_vu=None, device="cpu"):
        self.patches.append(pixels_vu.copy())
        pixels_vu = torch.as_tensor(pixels_vu, dtype=torch.float32, device=device)
        v, u = pixels_vu.unbind(-1)
        x = torch.full_like(u, -8.0)
        origins = torch.stack((x, u / 2.0, (v - 1.5) / 2.0), dim=-1)
        directions = torch.zeros_like(origins)
        directions[:, 0] = 1.0
        return (origins[None], directions[None],
                torch.full_like(origins[None, :, 0], 20.0))


class VolMoVisTests(unittest.TestCase):
    def test_paper_and_smoke_configuration(self):
        config = VolMoVisConfig()
        self.assertEqual(config.spatial_resolution_xyz, (160, 160, 130))
        self.assertEqual(config.temporal_resolution, 30)
        self.assertEqual(config.deformation_scales, (1.0,))
        self.assertEqual(config.reference_channels, 32)
        self.assertEqual(config.deformation_channels, 12)
        self.assertEqual(config.hidden_layers, 4)
        self.assertEqual((config.reference_epochs, config.deformation_epochs,
                          config.joint_epochs), (2000, 400, 800))
        self.assertEqual((config.patch_size, config.samples_per_ray), (32, 196))
        self.assertEqual((config.dssim_weight, config.tv_weight), (0.1, 0.0001))

    def test_reference_product_and_hexplane_multiscale(self):
        config = VolMoVisConfig.smoke(deformation_scales=(0.5, 1.0))
        model = VolMoVis(config)
        xyz = torch.zeros(4, 3)
        with torch.no_grad():
            for level in model.reference_encoder.levels:
                for index, plane in enumerate(level):
                    plane.fill_(index + 2)
            for level in model.deformation_encoder.levels:
                for plane in level:
                    plane.fill_(2.0)
        ref_features = model.reference_encoder(xyz)
        self.assertTrue(torch.all(ref_features == 24.0))
        phase = torch.zeros(4, 1)
        deformations = model.deformation_encoder(torch.cat((xyz, phase), dim=-1))
        self.assertEqual(deformations.shape[-1], 2 * config.deformation_channels)
        self.assertTrue(torch.all(deformations == 64.0))
        self.assertTrue(torch.all(model.displacement(xyz, 0.5) == 0.0))

    def test_reference_volume_and_integer_labels_share_backward_warp(self):
        model = VolMoVis(VolMoVisConfig.smoke()).eval()
        shape = (3, 4, 5)
        reference = torch.arange(60, dtype=torch.float32).reshape(shape)
        labels = (reference + 1).to(torch.int64)
        with torch.no_grad():
            model.deformation_head[-1].bias[:] = torch.tensor([2.0 / 5, 0.0, 0.0])
        frame = model.render_dynamic(
            0.42, reference_volume=reference, reference_mask=labels,
            return_displacement=True, chunk_points=7,
        )
        self.assertEqual(frame.mask.dtype, torch.int64)
        torch.testing.assert_close(frame.volume[..., :-1], reference[..., 1:])
        torch.testing.assert_close(frame.mask[..., :-1], labels[..., 1:])
        torch.testing.assert_close(frame.volume[..., -1], torch.zeros(3, 4), atol=4e-5, rtol=0)
        self.assertTrue(torch.all(frame.mask[..., -1] == 0))
        torch.testing.assert_close(
            frame.displacement_xyz_normalized, torch.tensor([0.4, 0.0, 0.0]).expand(*shape, 3)
        )

    def test_ray_sampling_has_physical_lengths_and_misses_integrate_to_zero(self):
        origins = torch.tensor([[[-8.0, 1.0, 0.0], [-8.0, 10.0, 0.0]]])
        directions = torch.tensor([[[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]])
        max_lengths = torch.tensor([[20.0, 20.0]])
        normalized, widths = sample_rays(
            origins, directions, max_lengths, ProjectionStub.geometry,
            samples_per_ray=2, generator=None,
        )
        torch.testing.assert_close(normalized[0, 0, :, 0], torch.tensor([-0.5, 0.5]))
        torch.testing.assert_close(normalized[0, 0, :, 1:], torch.zeros(2, 2))
        # Deterministic test samples at stratum midpoints. Eq. 11 uses adjacent
        # samples and the exit point as the final endpoint.
        torch.testing.assert_close(widths[0, 0], torch.tensor([5.0, 2.5]))
        self.assertTrue(torch.all(widths[0, 1] == 0.0))

    def test_projection_loss_uses_transmission_and_is_differentiable(self):
        prediction = torch.full((1, 1, 3, 3), 0.7, requires_grad=True)
        target = torch.full_like(prediction, 0.2)
        mse, dssim = projection_loss(prediction, target)
        expected = (torch.exp(torch.tensor(-0.7)) - torch.exp(torch.tensor(-0.2))).square()
        torch.testing.assert_close(mse, expected)
        self.assertGreater(float(dssim), 0.0)
        (mse + 0.1 * dssim).backward()
        self.assertTrue(torch.all(prediction.grad > 0))
        mse, dssim = projection_loss(target, target)
        self.assertEqual(float(mse), 0.0)
        torch.testing.assert_close(dssim, torch.tensor(0.0), atol=1e-6, rtol=0)

    def test_training_uses_reference_bin_then_all_views_and_renders(self):
        case = ProjectionStub()
        config = VolMoVisConfig.smoke(steps_per_epoch=None)
        model = fit_volmovis(case, config, "cpu")
        self.assertEqual([row["stage"] for row in model.history],
                         ["reference", "deformation", "joint"])
        self.assertEqual([row["steps"] for row in model.history], [2, 4, 4])
        self.assertEqual({row[0] for row in case.reads[:2]}, {0, 2})
        self.assertEqual({row[0] for row in case.reads[2:6]}, {0, 1, 2, 3})
        self.assertEqual({row[0] for row in case.reads[6:]}, {0, 1, 2, 3})
        for patch in case.patches:
            self.assertEqual(patch.shape, (config.patch_size ** 2, 2))
        self.assertTrue(torch.isfinite(model.render_phase(case, 5)).all())
        a, b = model.render_phase(case, 5), model.render_phase(case, 9)
        self.assertEqual(a.shape, case.output_shape_zyx)
        self.assertFalse(torch.equal(a, b))
        with self.assertRaisesRegex(ValueError, "phase label"):
            model.render_phase(case, 99)
        case.phase_labels = (5, 7, 9)
        case.phase_value = {5: 0.0, 7: 0.5, 9: 1.0}.__getitem__
        torch.testing.assert_close(
            model.render_phase(case, 7),
            model.render_dynamic(0.5, case.output_shape_zyx).volume,
        )


if __name__ == "__main__":
    unittest.main()
