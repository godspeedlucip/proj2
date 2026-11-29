import numpy as np
import unittest
import torch
from torch import nn

from rstar_comparison.pmf_dreme import (
    DREMEConfig,
    PMFSTINRConfig,
    SplineMotion,
    _augment_scores,
    _inverse_displacement,
    _voxel_grid,
    fit_dreme,
    fit_pmf_stinr,
)


class MovingPhantom:
    """A tiny nonstationary volume with differentiable two-axis projections."""

    output_shape_zyx = (4, 6, 6)
    geometry = {"voxel_spacing_zyx_mm": (1.0, 1.0, 1.0)}
    angles_rad = np.arange(6, dtype=np.float32) * np.pi / 3
    state_labels = np.array(["exhale", "inhale"] * 3)
    phase_labels = ("exhale", "inhale")
    scan_time = np.linspace(0, 1, 6, dtype=np.float32)
    view_indices = np.arange(6)

    def __init__(self):
        self.image = torch.zeros(self.output_shape_zyx)
        self.image[1:3, 1:3, 2:4] = 0.6
        self.measured = torch.stack([
            self.project(self.image.roll(row % 2, -2), [row], backend="analytic")[0]
            for row in self.view_indices
        ]).numpy()
        self.augmented_angles = []

    def read_views(self, rows):
        return self.measured[rows]

    def initial_fdk(self, row_indices=None, shape_zyx=None):
        assert row_indices is None
        volume = (self.image + self.image.roll(1, -2)) / 2
        return torch.nn.functional.interpolate(
            volume[None, None], size=shape_zyx, mode="trilinear", align_corners=False
        )[0, 0].numpy()

    def project(self, volume, rows, backend):
        return self.project_angles(volume, self.angles_rad[rows], backend, augmented=False)

    def project_angles(self, volume, angles_rad, backend, augmented=True):
        assert backend == "analytic"
        view_x = volume.mean(-1)
        view_y = volume.mean(-2)
        if augmented:
            self.augmented_angles.extend(angles_rad)
        return torch.stack([
            torch.nn.functional.interpolate(
                (view_x * np.cos(angle) ** 2 + view_y * np.sin(angle) ** 2)[None, None],
                size=(4, 6), mode="bilinear", align_corners=False,
            )[0, 0]
            for angle in angles_rad
        ])


class DynamicReconstructionTests(unittest.TestCase):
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


    def test_motion_augmentation_draws_correlated_and_per_component_factors(self):
        rng = np.random.default_rng(15)
        scores = torch.ones(4, 3, 3)
        angle_only = _augment_scores(scores, rng, deform=False)
        moved = _augment_scores(scores, rng, deform=True)
        torch.testing.assert_close(angle_only, scores)
        assert torch.all((0.6 * 0.8 <= moved) & (moved <= 2.0 * 1.2))
        assert torch.all(moved.amax((1, 2)) / moved.amin((1, 2)) <= 1.2 / 0.8)
        assert moved.std() > 0


    def test_pmf_stinr_fits_time_without_phase_labels_and_renders_phase_outputs(self):
        case = MovingPhantom()
        config = PMFSTINRConfig.smoke(backend="analytic", seed=19, stage_epochs=(12,) * 10)
        phase_labels = case.state_labels
        case.state_labels = None
        fit = fit_pmf_stinr(case, config, "cpu")
        assert [row["stage"] for row in fit.history] == [
            "I-a", "I-b", "II-coarse", "II-middle", "II-fine", "II-refine", "III",
            "IV-a", "IV-b", "V",
        ]
        assert all(row["steps"] > 0 and np.isfinite(row["loss"]) for row in fit.history)
        case.state_labels = phase_labels
        exhale = fit.render_phase(case, "exhale")
        inhale = fit.render_phase(case, "inhale")
        assert exhale.shape == case.output_shape_zyx
        assert torch.isfinite(exhale).all()
        assert (exhale - inhale).abs().max() > 1e-7
        assert fit.motion.control[2].abs().sum() > 0


    def test_dreme_fits_with_angle_and_deformation_augmentation_and_single_frame_inference(self):
        case = MovingPhantom()
        config = DREMEConfig.smoke(backend="analytic", seed=19)
        phase_labels = case.state_labels
        case.state_labels = None
        fit = fit_dreme(case, config, "cpu")
        assert [row["stage"] for row in fit.history] == [
            "I-a", "I-b", "I-c", "II-a", "II-b", "II-c", "II-d",
        ]
        assert set(fit.history[2]["terms"]) == {
            "projection", "tv", "mbc", "zero_mean", "self_consistency"
        }
        assert set(fit.history[-1]["terms"]) == {"augmentation"}
        assert all(row["steps"] > 0 and np.isfinite(row["loss"]) for row in fit.history)
        assert case.augmented_angles
        assert not np.isin(case.augmented_angles, case.angles_rad).any()
        assert len([layer for layer in fit.encoder.modules() if isinstance(layer, nn.Conv2d)]) == 6
        frame = fit.render_projection(case.read_views([1])[0])
        assert frame.shape == case.output_shape_zyx
        assert torch.isfinite(frame).all()
        new_angle = [0.371]
        novel_projection = case.project_angles(frame, new_angle, backend="analytic")[0]
        assert torch.isfinite(fit.render_projection(novel_projection)).all()
        case.state_labels = phase_labels
        assert fit.render_phase(case, "exhale").shape == frame.shape
        assert fit.motion.control[2].abs().sum() > 0
