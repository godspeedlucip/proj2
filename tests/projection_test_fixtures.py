"""Small synthetic scan fixtures for the Gaussian and INR paper tests."""

import math

import numpy as np
import torch

from rstar_comparison.shared.gaussian_ops import gaussian_line_integrals

class PhantomCase:
    def __init__(self):
        self.angles_rad = np.arange(6) * (2 * math.pi / 6)
        self.state_labels = np.array([1, 2, 1, 2, 1, 2])
        self.view_indices = np.arange(6)
        self.phase_labels = (1, 2)
        self.scan_time = np.linspace(0, 1, 6)
        self.phase_time = np.array([0., 0.5] * 3)
        self.output_shape_zyx = (8, 8, 8)
        self.geometry = {
            "volume_spacing_zyx_mm": [1.0, 1.0, 1.0],
            "nDetector_vu": [8, 8], "dDetector_vu_mm": [1.5, 1.5],
            "DSO_mm": 30., "DSD_mm": 45.,
        }
        views = []
        for i in self.view_indices:
            o, d, length = self.rays([i])
            center = torch.tensor([[0.5, 0., -0.6 if i % 2 == 0 else 0.6]])
            views.append(gaussian_line_integrals(o[0], d[0], length[0], center,
                         torch.eye(3)[None] / 1.5**2, torch.tensor([0.075])).reshape(8, 8))
        self.projections = torch.stack(views).numpy()

    def rays(self, view_indices, pixels_vu=None, device="cpu"):
        if pixels_vu is None:
            pixels_vu = np.indices((8, 8)).reshape(2, -1).T
        v, u = torch.as_tensor(pixels_vu, device=device, dtype=torch.float32).T
        a = torch.as_tensor(self.angles_rad[np.asarray(view_indices)], device=device, dtype=torch.float32)
        r = torch.stack((a.cos(), a.sin(), torch.zeros_like(a)), dim=-1)
        e_u = torch.stack((-a.sin(), a.cos(), torch.zeros_like(a)), dim=-1)
        e_v = r.new_tensor([0., 0., 1.])
        origins = (30 * r[:, None]).expand(-1, len(v), -1)
        detector = -15 * r[:, None] + (u[None, :, None] - 3.5) * 1.5 * e_u[:, None]
        detector = detector + (v[None, :, None] - 3.5) * 1.5 * e_v
        direction = detector - origins
        length = direction.norm(dim=-1)
        return origins, direction / length[..., None], length

    def read_views(self, view_indices):
        return self.projections[np.asarray(view_indices)]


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
