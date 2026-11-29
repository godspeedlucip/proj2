import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from rstar_comparison.acquisition import project_volume
from rstar_comparison.precise4d.model import (
    Precise4D, Precise4DConfig, PrecisePrior, amsterdam_shroud_phases,
    displacement_kl, fit_precise4d, sequence_windows, warp_reference,
)


SHAPE = (4, 6, 8)
GEOMETRY = {
    "DSO": 500.0, "DSD": 1000.0, "nDetector": (8, 8), "dDetector": (1.4, 1.4),
    "shape_zyx": SHAPE, "voxel_spacing_zyx_mm": (1.2, 1.0, 1.5),
    "center_zyx_mm": (0.2, 0.0, -0.5),
}


def independent_prior():
    z, y, x = np.indices(SHAPE, dtype=np.float32)
    body = (z - 2) ** 2 / 3 + (y - 3) ** 2 / 5 + (x - 4) ** 2 / 8 < 1
    reference = body.astype(np.float32) * 0.025
    reference[:, 3, 4] += 0.01
    dvf = np.zeros((2, *SHAPE, 3), dtype=np.float32)
    dvf[1, ..., 0] = 0.6
    return PrecisePrior(reference, dvf, (1, 2), "independent-synthetic-planning",
                        GEOMETRY["voxel_spacing_zyx_mm"], GEOMETRY["center_zyx_mm"],
                        bone_mask_zyx=reference > 0.024)


class TreatmentCase:
    phase_labels = (1, 2)
    output_shape_zyx = SHAPE
    geometry = GEOMETRY
    angles_rad = np.linspace(0.0, 2.6, 6, dtype=np.float32)
    state_labels = np.array([1, 2, 1, 1, 2, 1])

    def __init__(self):
        estimated = torch.zeros(SHAPE)
        estimated[1:3, 1:4, 3:6] = 0.031
        self.measured = project_volume(estimated, GEOMETRY, self.angles_rad, "pytorch").numpy()

    def read_views(self, rows):
        return self.measured[np.asarray(rows)]

    def project(self, volume, rows, backend="pytorch"):
        return project_volume(volume, GEOMETRY, self.angles_rad[np.asarray(rows)], backend)


class PreciseTests(unittest.TestCase):
    def test_chronological_windows_with_gap(self):
        np.testing.assert_array_equal(sequence_windows(8, 3, 2),
                                      [[0, 2, 4], [1, 3, 5], [2, 4, 6], [3, 5, 7]])
        with self.assertRaisesRegex(ValueError, "too few"):
            sequence_windows(3, 3, 2)

    def test_hilbert_phase_tracks_shroud_displacement(self):
        z = np.arange(64)[:, None]
        time = np.arange(100) * 2 * np.pi / 20
        shifted = 30 + 5 * np.sin(time)
        views = np.stack([np.broadcast_to(0.6 - 0.4 / (1 + np.exp(-(z - x) / 1.5)),
                                           (64, 48)) for x in shifted]).astype(np.float32)
        signal, bins = amsterdam_shroud_phases(views, bins=10, unsharp_window=39)
        self.assertEqual(signal.shape, (100,))
        self.assertGreater(abs(np.corrcoef(signal[10:-10], shifted[10:-10])[0, 1]), 0.85)
        self.assertGreaterEqual(len(np.unique(bins)), 8)
        self.assertTrue(np.array_equal(bins[43:50], bins[63:70]) or
                        np.mean(np.abs(bins[43:50] - bins[63:70])) <= 1.0)
        with self.assertRaisesRegex(ValueError, "respiratory"):
            amsterdam_shroud_phases(np.zeros_like(views), bins=10)

    def test_independent_prior_npz_round_trip_and_geometry(self):
        source = independent_prior()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "prior.npz"
            np.savez(path, reference_mu_zyx=source.reference_mu_zyx,
                     mean_dvf_mm_xyz=source.mean_dvf_mm_xyz, phase_labels=source.phase_labels,
                     source_id=source.source_id, voxel_spacing_zyx_mm=source.voxel_spacing_zyx_mm,
                     center_zyx_mm=source.center_zyx_mm, bone_mask_zyx=source.bone_mask_zyx)
            loaded = PrecisePrior.from_npz(path)
        loaded.validate_case(TreatmentCase())
        np.testing.assert_array_equal(loaded.mean_dvf_mm_xyz, source.mean_dvf_mm_xyz)
        self.assertEqual(loaded.source_id, source.source_id)
        wrong = TreatmentCase()
        wrong.geometry = dict(GEOMETRY, center_zyx_mm=(5, 0, 0))
        with self.assertRaisesRegex(ValueError, "grid"):
            loaded.validate_case(wrong)

    def test_niftyreg_command_uses_fixed_phase_and_backward_field(self):
        import nibabel as nib

        reference_hu = np.zeros(SHAPE, dtype=np.float32)
        planning_hu = np.stack((reference_hu + 5, reference_hu + 10))
        phase_values = []

        def emulate(command, **kwargs):
            fixed = nib.load(command[command.index("-ref") + 1])
            if command[0] == "reg_f3d":
                moving = nib.load(command[command.index("-flo") + 1])
                self.assertTrue((moving.get_fdata() == 0).all())
                self.assertIn("--lncc", command)
                self.assertIn("300", command)
                self.assertIn("0.015", command)
                phase_values.append(float(fixed.get_fdata().mean()))
            else:
                self.assertEqual(command[0], "reg_transform")
                self.assertIn("-disp", command)
                field = np.zeros((*SHAPE[::-1], 1, 3), dtype=np.float32)
                field[..., 0] = phase_values[-1] / 10
                nib.save(nib.Nifti1Image(field, fixed.affine), command[-1])

        with patch("rstar_comparison.precise4d.model.subprocess.run", side_effect=emulate) as run:
            prior = PrecisePrior.from_planning_cts(
                reference_hu, planning_hu, (1, 2), "independent-planning", GEOMETRY,
            )
        self.assertEqual(run.call_count, 4)
        self.assertEqual(phase_values, [5, 10])
        np.testing.assert_allclose(prior.reference_mu_zyx, 0.02)
        np.testing.assert_allclose(prior.mean_dvf_mm_xyz[0, ..., 0], 0.5)
        np.testing.assert_allclose(prior.mean_dvf_mm_xyz[1, ..., 0], 1.0)
        np.testing.assert_allclose(prior.mean_dvf_mm_xyz[..., 1:], 0.0)

    def test_pullback_warp_and_kl(self):
        reference = torch.arange(np.prod(SHAPE), dtype=torch.float32).reshape(SHAPE)
        dvf = torch.zeros(*SHAPE, 3)
        dvf[..., 0] = 1.5
        warped = warp_reference(reference, dvf, GEOMETRY["voxel_spacing_zyx_mm"])
        torch.testing.assert_close(warped[..., :-1], reference[..., 1:])
        torch.testing.assert_close(warped[..., -1], torch.zeros(SHAPE[:-1]), atol=1e-4, rtol=0)
        prior_mean = torch.zeros_like(dvf)
        torch.testing.assert_close(displacement_kl(prior_mean, prior_mean, prior_mean),
                                   torch.tensor(0.0))
        torch.testing.assert_close(displacement_kl(dvf, prior_mean, prior_mean),
                                   torch.tensor(0.5 * 1.5 ** 2 / 3))

    def test_posterior_and_training_return_sequence_and_phase_outputs(self):
        torch.manual_seed(2)
        case = TreatmentCase()
        prior = independent_prior()
        cfg = Precise4DConfig.smoke()
        model = fit_precise4d(case, prior, cfg, "cpu")
        self.assertEqual(model.config.phase_source, "simulation_labels")
        self.assertGreaterEqual(model.history[0]["kl"], 0)
        self.assertTrue(np.isfinite(list(model.history[0].values())).all())
        sequence = model.predict_sequence(case, [0, 1])
        self.assertEqual(tuple(sequence.mean_mm_xyz.shape), (2, *SHAPE, 3))
        self.assertEqual(tuple(sequence.volumes.shape), (2, *SHAPE))
        self.assertTrue((sequence.std_mm_xyz > 0).all())
        self.assertTrue(torch.isfinite(sequence.volumes).all())
        self.assertEqual(tuple(model.render_phase(case, 2).shape), SHAPE)
        with self.assertRaisesRegex(ValueError, "chronological"):
            model.predict_sequence(case, [1, 0])
        with self.assertRaisesRegex(ValueError, "phase label"):
            model.render_phase(case, 100)
        fresh = Precise4D(prior, cfg)
        self.assertFalse(torch.equal(model.mean_head.weight, fresh.mean_head.weight))


if __name__ == "__main__":
    unittest.main()
