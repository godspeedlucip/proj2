"""Geometry and projection tests for the raw-view comparison methods."""
import os
from pathlib import Path
import unittest

import numpy as np
import torch

from rstar_comparison.acquisition import ProjectionCase, cone_beam_rays, project_volume, ray_box_interval


GEOMETRY = {
    "DSO": 600.0, "DSD": 1200.0, "nDetector": [37, 39], "dDetector": [1.0, 1.0],
    "shape_zyx": [17, 19, 21], "voxel_spacing_zyx_mm": [1.0, 1.0, 1.0],
    "center_zyx_mm": [0.0, 0.0, 0.0], "COR": 0.0, "offDetector": [0, 0],
    "rotDetector": [0, 0, 0],
}


class GeometryTests(unittest.TestCase):
    def test_valid_source_detector_world_coordinates(self):
        pixels = [[18, 19], [19, 20]]
        source, direction, distance = cone_beam_rays(GEOMETRY, [0.0, np.pi / 2], pixels)
        endpoints = source + direction * distance[..., None]
        torch.testing.assert_close(source[0, 0], torch.tensor([600.0, 0.0, 0.0]))
        torch.testing.assert_close(endpoints[0, 1], torch.tensor([-600.0, 1.0, 1.0]), atol=1e-4, rtol=0)
        torch.testing.assert_close(endpoints[1, 1], torch.tensor([-1.0, -600.0, 1.0]), atol=1e-4, rtol=0)
        torch.testing.assert_close(torch.linalg.vector_norm(direction, dim=-1), torch.ones_like(distance))

    def test_missed_parallel_ray_has_zero_length(self):
        origins = torch.tensor([[[2.0, 0.0, 0.0], [2.0, 5.0, 0.0], [2.0, 0.0, 0.0]]])
        directions = torch.tensor([[[-1.0, 0.0, 0.0]]]).expand_as(origins)
        lengths = torch.tensor([[4.0, 4.0, 0.5]])
        lower, upper = [-1] * 3, [1] * 3
        near, far = ray_box_interval(origins, directions, lengths, lower, upper)
        torch.testing.assert_close(far - near, torch.tensor([[2.0, 0.0, 0.0]]))

    def test_physical_length_and_gradient_on_coarse_grid(self):
        volume = torch.full((5, 7, 9), .02, requires_grad=True)
        p = project_volume(volume, GEOMETRY, [0.0, np.pi / 2], backend="pytorch")
        central = p[:, 18, 19]
        torch.testing.assert_close(central, torch.tensor([.42, .38]), atol=1e-5, rtol=0)
        central.sum().backward()
        self.assertTrue(torch.isfinite(volume.grad).all())
        torch.testing.assert_close(volume.grad.sum(), torch.tensor(40.0), atol=1e-4, rtol=0)

    @unittest.skipUnless(os.environ.get("RSTAR_TEST_TIGRE"), "set RSTAR_TEST_TIGRE to run native CUDA")
    def test_offset_bead_alignment_with_tigre(self):
        volume = torch.zeros(GEOMETRY["shape_zyx"])
        volume[10:13, 12:16, 14:17] = .02
        volume.requires_grad_()
        angles = [0.0, np.pi / 2, np.pi, 1]
        siddon = project_volume(volume, GEOMETRY, angles)
        march = project_volume(volume, GEOMETRY, angles, backend="pytorch")

        def centroid(projected):
            v = torch.arange(projected.shape[1]).reshape(-1, 1)
            u = torch.arange(projected.shape[2]).reshape(1, -1)
            return torch.stack([(projected * ax).sum((1, 2)) / projected.sum((1, 2)) for ax in (v, u)], dim=1)

        torch.testing.assert_close(centroid(siddon), centroid(march), rtol=0, atol=.55)
        siddon.square().mean().backward()
        self.assertGreater(volume.grad.abs().sum().item(), 0)


@unittest.skipUnless(os.environ.get("RSTAR_PROJECTION_MANIFEST"), "set RSTAR_PROJECTION_MANIFEST for real manifest check")
class AcquisitionManifestTests(unittest.TestCase):
    def test_phantom_reads_selected_rows_and_resamples_target_grid(self):
        manifest = Path(os.environ["RSTAR_PROJECTION_MANIFEST"])
        case = ProjectionCase.from_manifest(manifest, "phantom_0", fit_shape_zyx=(8,16,16))
        self.assertEqual(case.output_shape_zyx, (8,16,16))
        self.assertEqual(case.evaluation_shape_zyx, (16,32,32))
        self.assertEqual(len(case.phase_labels), 10)
        np.testing.assert_allclose(case.read_views([6, 0, 6]), case.read_views([0, 6])[[1,0,1]])
        a = case.to_evaluation_grid(torch.ones(case.output_shape_zyx))
        self.assertEqual(tuple(a.shape), case.evaluation_shape_zyx)
        torch.testing.assert_close(a, torch.ones_like(a))

