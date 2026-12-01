import unittest

import numpy as np

from piccs.cases import grid
from piccs.fdk import pad_detector
from piccs.operators import available_cuda, backproject, export_volume, forward, make_geometry


def geometry_case():
    g = grid([21] * 3, [1.] * 3, [0.] * 3)
    return dict(key="off-axis sphere", shape=[2, 35, 35], detector_spacing=[1.] * 2,
                fit_grid=g, rows=[
                    dict(view_id=i, angle_rad=float(a), dso=80., dsd=120.,
                         offset_vu=[0., 0.], detector_rotation=[0.] * 3)
                    for i, a in enumerate([0, np.pi / 2])])


class GeometryTest(unittest.TestCase):
    def test_physical_resampling_nonzero_origin(self):
        source = grid([7, 7, 7], [2, 1, 1], [4, -2, 3])
        target = grid([3, 3, 3], [2, 1, 1], [6, -1, 2])
        x = np.zeros(source["shape"], np.float32)
        x[4, 4, 2] = 7  # world [6,-1,2]
        y = export_volume(x, source, target)
        self.assertEqual(y[1, 1, 1], 7)
        self.assertEqual(np.count_nonzero(y), 1)

    def test_padding_preserves_reference_asymmetric_extension(self):
        rays = np.array([[[1, 2, 3], [4, 5, 6]]], dtype=np.float32)
        np.testing.assert_array_equal(pad_detector(rays, (1, 2)),
            [[[2, 1, 1, 2, 3, 2, 3], [2, 1, 1, 2, 3, 2, 3],
              [5, 4, 4, 5, 6, 5, 6], [5, 4, 4, 5, 6, 5, 6]]])

    def test_geometry_uses_non_contiguous_order(self):
        case = geometry_case()
        case["rows"][1]["offset_vu"] = [-2., 3.]
        case["rows"][1]["dso"] = 79.
        g = make_geometry(case, [1, 0], case["fit_grid"])
        np.testing.assert_allclose(g.angles, [np.pi / 2, 0.], atol=1e-6)
        np.testing.assert_allclose(g.offDetector, [[-2., 3.], [0., 0.]])
        np.testing.assert_allclose(g.DSO, [79., 80.])

    @unittest.skipUnless(available_cuda(), "TIGRE CUDA unavailable")
    def test_gpu_center_and_off_axis_sphere(self):
        case = geometry_case()
        geo = make_geometry(case, [0, 1], case["fit_grid"])
        z, y, x = np.ogrid[-10:11, -10:11, -10:11]
        center = (z*z + y*y + x*x <= 4).astype("float32")
        offset = ((z-2)**2 + (y-3)**2 + (x-4)**2 <= 4).astype("float32")
        def centroids(rays):
            uv = np.indices(rays.shape[1:]) - 17
            return np.array([(uv * a).sum((1, 2)) / a.sum() for a in rays])
        np.testing.assert_allclose(centroids(forward(center, geo)), 0., atol=.25)
        points = centroids(forward(offset, geo))
        np.testing.assert_allclose(points[:, 0], [3.16, 3.12], atol=.45)
        np.testing.assert_allclose(points[:, 1], [4.74, -6.23], atol=.55)
        recon = backproject(forward(center, geo), geo)
        self.assertEqual(recon.shape, center.shape)
        self.assertGreater(recon[10, 10, 10], recon[0, 0, 0])
