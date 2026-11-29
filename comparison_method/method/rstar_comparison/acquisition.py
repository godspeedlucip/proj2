"""Physical cone-beam acquisition and a matched RSTAR image-grid adapter."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.nn import functional as F

from rstar4d.data.contracts import read_manifest, validate_case
from rstar4d.simulation.reference import TigreTool, apply_reconstruction_calibration
from rstar4d.utils.io import canonical_hash, sha256


def _sized_geometry(geometry, shape):
    shape = tuple(shape)
    if len(shape) != 3 or any(not isinstance(n, (int, np.integer)) or n < 1 for n in shape):
        raise ValueError("Expected three positive ZYX voxel counts")
    old_size = np.asarray(geometry["shape_zyx"]) * np.asarray(geometry["voxel_spacing_zyx_mm"])
    spacing = old_size / shape
    result = dict(geometry, shape_zyx=list(shape), voxel_spacing_zyx_mm=spacing.tolist())
    origin = np.asarray(result["center_zyx_mm"]) - (np.asarray(shape) - 1) * spacing / 2
    transform = np.diag([*spacing, 1.0])
    transform[:3, 3] = origin
    result["voxel_to_scanner_zyx"] = transform.tolist()
    return result


def grid_bounds(geometry):
    """Physical voxel-edge box in scanner XYZ millimetres."""
    size = np.asarray(geometry["shape_zyx"]) * np.asarray(geometry["voxel_spacing_zyx_mm"])
    center = np.asarray(geometry["center_zyx_mm"])
    return (center - size / 2)[::-1].copy(), (center + size / 2)[::-1].copy()


def _validate_angles(angles):
    result = np.asarray(angles, dtype=np.float32)
    if result.ndim != 1 or result.size == 0 or not np.isfinite(result).all():
        raise ValueError("Expected a nonempty finite one-dimensional array of gantry angles")
    return result


def _detector_rotation(angles, like):
    roll, pitch, yaw = like.new_tensor(angles).unbind()
    c, s = torch.cos, torch.sin
    z, one = like.new_zeros(()), like.new_ones(())
    rx = torch.stack((one, z, z, z, c(yaw), -s(yaw), z, s(yaw), c(yaw))).reshape(3, 3)
    ry = torch.stack((c(pitch), z, s(pitch), z, one, z, -s(pitch), z, c(pitch))).reshape(3, 3)
    rz = torch.stack((c(roll), -s(roll), z, s(roll), c(roll), z, z, z, one)).reshape(3, 3)
    return rz @ ry @ rx


def cone_beam_rays(geometry, angles_rad, pixels_vu=None, device="cpu"):
    """Scanner XYZ source and unit directions for detector [view, V, U] order."""
    angles = torch.as_tensor(_validate_angles(angles_rad), device=device)
    height, width = geometry["nDetector"]
    if pixels_vu is None:
        v, u = torch.meshgrid(torch.arange(height, device=device), torch.arange(width, device=device), indexing="ij")
        pixels = torch.stack((v.flatten(), u.flatten()), dim=1)
    else:
        pixels = torch.as_tensor(pixels_vu, device=device)
        if (pixels.ndim != 2 or pixels.shape[1] != 2 or not len(pixels)
                or pixels.is_floating_point() or (pixels < 0).any()
                or (pixels[:, 0] >= height).any() or (pixels[:, 1] >= width).any()):
            raise ValueError("Expected integer detector coordinates [R,2] in VU order")
    dso, dsd = geometry["DSO"], geometry["DSD"]
    dv, du = geometry["dDetector"]
    v = (pixels[:, 0] - (height - 1) / 2) * dv
    u = (pixels[:, 1] - (width - 1) / 2) * du
    local = torch.stack((torch.zeros_like(u), u, v), dim=-1)
    detector = local @ _detector_rotation(geometry.get("rotDetector", (0, 0, 0)), angles).T
    offset_v, offset_u = geometry.get("offDetector", (0, 0))
    cor = geometry.get("COR", 0.0)
    detector = detector + angles.new_tensor((dso - dsd, offset_u + cor, offset_v))
    source = angles.new_tensor((dso, cor, 0)).view(1, 3)
    cosine, sine = angles.cos()[:, None], angles.sin()[:, None]

    def rotate(points):
        x, y, z = points.T
        return torch.stack((cosine * x - sine * y, sine * x + cosine * y, z.expand(len(angles), -1)), dim=-1)

    origins = rotate(source).expand(-1, len(pixels), -1)
    delta = rotate(detector) - origins
    lengths = torch.linalg.vector_norm(delta, dim=-1)
    return origins, delta / lengths[..., None], lengths


def ray_box_interval(origins, directions, lengths, lower_xyz, upper_xyz):
    """Clip finite source-detector segments to an axis-aligned physical box."""
    lo, hi = (torch.as_tensor(value, dtype=origins.dtype, device=origins.device) for value in (lower_xyz, upper_xyz))
    parallel = directions.abs() < 1e-9
    safe_direction = torch.where(parallel, torch.ones_like(directions), directions)
    first, second = (lo - origins) / safe_direction, (hi - origins) / safe_direction
    near_axes = torch.minimum(first, second).masked_fill(parallel, -torch.inf)
    far_axes = torch.maximum(first, second).masked_fill(parallel, torch.inf)
    near = torch.minimum(near_axes.amax(-1).clamp_min(0), lengths)
    far = torch.minimum(far_axes.amin(-1), lengths)
    outside = (parallel & ((origins < lo) | (origins > hi))).any(-1)
    return near, torch.where(outside, near, torch.maximum(near, far))


def tigre_geometry(geometry):
    """Build TIGRE geometry on the same center and physical voxel scale."""
    g = TigreTool.build_tigre_geometry(
        geometry["shape_zyx"], geometry["voxel_spacing_zyx_mm"],
        n_detector=geometry["nDetector"], d_detector=geometry["dDetector"],
        dso=geometry["DSO"], dsd=geometry["DSD"],
    )
    g.offOrigin = np.asarray(geometry["center_zyx_mm"], dtype=np.float32)
    g.offDetector = np.asarray(geometry.get("offDetector", [0, 0]), dtype=np.float32)
    g.rotDetector = np.asarray(geometry.get("rotDetector", [0, 0, 0]), dtype=np.float32)
    g.COR = float(geometry.get("COR", 0.0))
    return g


def _gpu_ids(device):
    from tigre.utilities.gpu import GpuIds

    devices = GpuIds()
    gpu = (device.index or 0) if device.type == "cuda" else 0
    if gpu not in devices.devices:
        raise RuntimeError(f"TIGRE device {gpu} unavailable")
    devices.devices = [gpu]
    return devices


class _TigreProjection(torch.autograd.Function):
    """Siddon forward with TIGRE's approximate matched Atb gradient."""

    @staticmethod
    def forward(ctx, volume, geometry, angles):
        import tigre

        g = tigre_geometry(geometry)
        ctx.geometry, ctx.angles, ctx.device = g, angles, volume.device
        result = tigre.Ax(np.ascontiguousarray(volume.detach().cpu().numpy()),
                          g, angles, projection_type="Siddon", gpuids=_gpu_ids(volume.device))
        return torch.as_tensor(result, device=volume.device)

    @staticmethod
    def backward(ctx, gradient):
        import tigre

        back = tigre.Atb(np.ascontiguousarray(gradient.detach().cpu().numpy()),
                         ctx.geometry, ctx.angles, backprojection_type="matched",
                         gpuids=_gpu_ids(ctx.device))
        return torch.as_tensor(back, device=ctx.device), None, None


def _torch_line_integrals(volume, geometry, angles):
    """Trilinear midpoint integration with the corresponding PyTorch adjoint."""
    origins, directions, lengths = cone_beam_rays(geometry, angles, device=volume.device)
    count, rays = lengths.shape
    origins, directions = origins.reshape(-1, 3), directions.reshape(-1, 3)
    lo, hi = [volume.new_tensor(x) for x in grid_bounds(geometry)]
    near, far = ray_box_interval(origins, directions, lengths.flatten(), lo, hi)
    diagonal = float(np.linalg.norm(np.asarray(geometry["shape_zyx"]) * geometry["voxel_spacing_zyx_mm"]))
    steps = max(1, int(np.ceil(2 * diagonal / min(geometry["voxel_spacing_zyx_mm"]))))
    weights = (torch.arange(steps, device=volume.device, dtype=volume.dtype) + .5) / steps
    projection = []
    for sl in range(0, len(origins), 2048):
        group = slice(sl, sl + 2048)
        span = far[group] - near[group]
        t = near[group, None] + span[:, None] * weights
        points = origins[group, None, :] + t[..., None] * directions[group, None, :]
        normalized = 2 * (points - lo) / (hi - lo) - 1
        samples = F.grid_sample(volume[None, None], normalized[None, :, :, None],
                                padding_mode="border", align_corners=False)[0, 0, :, :, 0]
        projection.append(samples.mean(-1) * span)
    return torch.cat(projection).reshape(count, *geometry["nDetector"])


def project_volume(volume, geometry, angles_rad, backend="tigre"):
    """Project one ZYX attenuation volume to physical, dimensionless line integrals."""
    if volume.ndim != 3 or not volume.is_floating_point():
        raise ValueError("Expected a floating ZYX volume")
    angles = _validate_angles(angles_rad)
    grid = _sized_geometry(geometry, volume.shape)
    volume = volume.float()
    if backend == "tigre":
        return _TigreProjection.apply(volume, grid, angles)
    if backend == "pytorch":
        return _torch_line_integrals(volume, grid, angles)
    raise ValueError(f"Unknown projection backend {backend!r}")


def _fit_geometry(metadata, shape):
    output = metadata["geometry"]
    diagonal = np.diag(output["voxel_spacing_zyx_mm"])
    if not np.allclose(np.asarray(output["voxel_to_scanner_zyx"])[:3, :3], diagonal):
        raise ValueError("RSTAR projection adaptation expects an axis-aligned output grid")
    if metadata.get("full_object_fov") and metadata.get("full_fov_verified_from_source_support"):
        physical = output
    else:
        keys = ("source_shape_zyx", "used_spacing_zyx_mm", "source_offOrigin_zyx_mm")
        if any(metadata.get(key) is None for key in keys):
            raise ValueError("Truncated FOV cases need original source shape, spacing and scanner center")
        source_shape, source_spacing, source_center = [metadata[key] for key in keys]
        physical = dict(output, shape_zyx=source_shape, voxel_spacing_zyx_mm=source_spacing, center_zyx_mm=source_center)
    return _sized_geometry(physical, physical["shape_zyx"] if shape is None else shape)


class ProjectionCase:
    """Read measured views only. Ground-truth voxel data stays in the evaluator."""

    @classmethod
    def from_manifest(cls, manifest, case_id, fit_shape_zyx=None):
        rows = read_manifest(manifest)
        row = next((row for row in rows if row["case_id"] == case_id), None)
        if row is None:
            raise ValueError(f"Case ID {case_id!r} is absent from the prepared manifest")
        if not row.get("projections") or not row.get("projections_sha256"):
            raise ValueError(f"Case {case_id!r} does not have a projection snapshot")
        if sha256(row["path"]) != row.get("sha256") or sha256(row["projections"]) != row["projections_sha256"]:
            raise ValueError("Prepared case or projection SHA-256 mismatch")
        metadata = validate_case(row["path"], require_target=False, full=False)["metadata"]
        return cls(row, metadata, fit_shape_zyx)

    def __init__(self, row, metadata, fit_shape_zyx=None):
        self.row, self.metadata = row, metadata
        self.phase_labels = tuple(metadata["phase_labels"])
        self.evaluation_geometry = metadata["geometry"]
        self.geometry = _fit_geometry(metadata, fit_shape_zyx)
        self.output_shape_zyx = tuple(self.geometry["shape_zyx"])
        self.evaluation_shape_zyx = tuple(self.evaluation_geometry["shape_zyx"])
        self.projection_path = Path(row["projections"])
        with h5py.File(self.projection_path, "r") as views:
            storage_geometry = json.loads(views.attrs["geometry_json"])
            if canonical_hash(storage_geometry) != canonical_hash(self.evaluation_geometry):
                raise ValueError("Paired image and projection geometry do not match")
            self.angles_rad = _validate_angles(views["angles_rad"][:])
            self.state_labels = np.asarray(views["state_label"])
            self.view_indices = np.asarray(views["projection_index"])
            self.cycle = np.asarray(views["cycle"]) if "cycle" in views else None
            self.branch = np.asarray(views["branch"]) if "branch" in views else None
            self.view_time_s = np.asarray(views["view_time_s"]) if "view_time_s" in views else None
            detector = views["mixed_line_integral"]
            if detector.shape != (len(self.angles_rad), *self.geometry["nDetector"]) or detector.dtype != np.float32:
                raise ValueError("Invalid saved detector array shape or dtype")
        if self.state_labels.shape != self.angles_rad.shape or self.view_indices.shape != self.angles_rad.shape:
            raise ValueError("Angles, view IDs and phase labels must correspond one to one")
        if (not np.issubdtype(self.view_indices.dtype, np.integer)
                or self.view_indices[0] < 0 or np.any(np.diff(self.view_indices) <= 0)):
            raise ValueError("Original acquisition IDs must be strictly increasing")
        if not set(self.state_labels).issubset(self.phase_labels):
            raise ValueError("Saved views reference unknown phase labels")
        if self.view_time_s is not None:
            elapsed = self.view_time_s - self.view_time_s[0]
            if (elapsed.shape != self.angles_rad.shape or not np.isfinite(elapsed).all()
                    or np.any(np.diff(elapsed) <= 0) or elapsed[-1] <= 0):
                raise ValueError("Invalid chronological timestamps")
            self.scan_time = (elapsed / elapsed[-1]).astype(np.float32)
        else:
            count = int(metadata.get("settings", {}).get("n_projections", self.view_indices[-1] + 1))
            if count < self.view_indices[-1] + 1:
                raise ValueError("View IDs exceed the scan length")
            self.scan_time = (self.view_indices / max(1, count - 1)).astype(np.float32)
        self.phase_time = np.asarray([self.phase_value(int(label)) for label in self.state_labels], dtype=np.float32)

    def __len__(self):
        return len(self.angles_rad)

    @property
    def bounds_xyz(self):
        return grid_bounds(self.geometry)

    def phase_value(self, label):
        periods = len(self.phase_labels) - (self.metadata["temporal_topology"] != "cyclic")
        return self.phase_labels.index(label) / periods

    def _rows(self, row_indices):
        if row_indices is None:
            return np.arange(len(self))
        selected = np.atleast_1d(row_indices)
        if (selected.ndim != 1 or not selected.size or not np.issubdtype(selected.dtype, np.integer)
                or (selected < 0).any() or (selected >= len(self)).any()):
            raise ValueError("Expected nonempty integer indices into saved view rows")
        return selected

    def read_views(self, row_indices=None):
        indices = self._rows(row_indices)
        selected, reverse = np.unique(indices, return_inverse=True)
        with h5py.File(self.projection_path, "r") as views:
            data = views["mixed_line_integral"][selected]
        if not np.isfinite(data).all():
            raise ValueError("Nonfinite line integrals")
        return data[reverse]

    def rays(self, row_indices, pixels_vu=None, device="cpu"):
        return cone_beam_rays(self.geometry, self.angles_rad[self._rows(row_indices)], pixels_vu, device=device)

    def project(self, volume, row_indices, backend="tigre"):
        return self.project_angles(volume, self.angles_rad[self._rows(row_indices)], backend)

    def project_angles(self, volume, angles_rad, backend="tigre"):
        return project_volume(volume, self.geometry, angles_rad, backend)

    def initial_fdk(self, row_indices=None, shape_zyx=None):
        """Projection-only FDK, always in uncalibrated physical attenuation units."""
        import tigre.algorithms

        rows = self._rows(row_indices)
        if len(rows) < 2 or np.any(np.diff(rows) <= 0):
            raise ValueError("FDK requires at least two chronological views")
        g = tigre_geometry(self.geometry if shape_zyx is None else _sized_geometry(self.geometry, shape_zyx))
        result = tigre.algorithms.fdk(self.read_views(rows), g, self.angles_rad[rows],
                                      filter=self.geometry.get("filter", "ram_lak"))
        if not np.isfinite(result).all():
            raise FloatingPointError("TIGRE FDK returned nonfinite voxels")
        return np.ascontiguousarray(result, dtype=np.float32)

    def to_evaluation_grid(self, volume):
        """Resample fit-grid physical attenuation to the RSTAR target grid and units."""
        tensor = torch.as_tensor(volume, dtype=torch.float32)
        if tensor.ndim != 3:
            raise ValueError("Expected a ZYX attenuation volume")
        source = _sized_geometry(self.geometry, tensor.shape)
        target = self.evaluation_geometry
        if all(np.allclose(source[key], target[key]) for key in (
                "shape_zyx", "voxel_spacing_zyx_mm", "center_zyx_mm")):
            result = tensor
        else:
            lo, hi = [tensor.new_tensor(value) for value in grid_bounds(source)]
            transform = np.asarray(target["voxel_to_scanner_zyx"])
            axes = [torch.arange(n, device=tensor.device, dtype=tensor.dtype) * scale + bias
                    for n, scale, bias in zip(self.evaluation_shape_zyx, np.diag(transform)[:3], transform[:3, 3])]
            parts = []
            for z in axes[0].split(16):
                xyz = torch.stack(torch.meshgrid(z, axes[1], axes[2], indexing="ij")[::-1], dim=-1)
                points = 2 * (xyz - lo) / (hi - lo) - 1
                out = F.grid_sample(tensor[None, None], points[None], padding_mode="border", align_corners=False)
                parts.append(out[0, 0].masked_fill((points.abs() > 1 + 1e-6).any(-1), 0))
            result = torch.cat(parts, dim=0)
        domain = self.metadata["intensity_domain"]
        application = self.metadata["calibration_application"]
        if domain == "mu" and application == "none":
            return result
        if domain == "calibrated_mu" and application == "post_fdk":
            polynomial = np.poly1d(self.metadata["calibration"]["coefficients"])
            calibrated = apply_reconstruction_calibration(result.detach().cpu().numpy().copy(), polynomial)
            return torch.as_tensor(calibrated, device=tensor.device)
        if domain == "hu" and application == "none":
            mu_water = self.metadata.get("mu_water")
            if mu_water is None or mu_water <= 0:
                raise ValueError("HU outputs require a positive mu_water")
            return 1000 * (result / mu_water - 1)
        raise ValueError(f"Unspecified output conversion from attenuation to {domain!r}/{application!r}")

