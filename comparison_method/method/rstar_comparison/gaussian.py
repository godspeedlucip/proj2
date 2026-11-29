"""Projection-only TG-Field and PMF-STGR reproductions for cone-beam acquisitions.

Coordinates are scanner (x, y, z) in mm. Rendered volumes are float32 attenuation
on the acquisition fitting grid in (z, y, x) order. See Gaussian methods notes.
"""
from __future__ import annotations

import math
from copy import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class VoxelGrid:
    shape: tuple[int, int, int]
    extent_zyx: tuple[float, float, float]
    center_zyx: tuple[float, float, float]

    @classmethod
    def from_case(cls, case, shape=None):
        original = tuple(case.output_shape_zyx)
        cfg = case.geometry
        spacing = cfg.get("voxel_spacing_zyx_mm", cfg.get("volume_spacing_zyx_mm"))
        if spacing is None:
            raise ValueError("Acquisition must specify voxel_spacing_zyx_mm")
        center = cfg.get("center_zyx_mm", (0., 0., 0.))
        return cls(original if shape is None else tuple(shape),
                   tuple(float(n * s) for n, s in zip(original, spacing)), tuple(center))

    def scales(self, ref):
        center = ref.new_tensor(self.center_zyx[::-1])
        extent = ref.new_tensor(self.extent_zyx[::-1])
        pitch = extent / ref.new_tensor(self.shape[::-1])
        return center - extent / 2, extent, pitch

    def points(self, ref):
        lower, _, pitch = self.scales(ref)
        z, y, x = (torch.arange(n, device=ref.device, dtype=ref.dtype) for n in self.shape)
        mesh = torch.stack(torch.meshgrid(z, y, x, indexing="ij")[::-1], dim=-1)
        return lower + (mesh + 0.5) * pitch

    def random_subvolume(self, side, rng):
        shape = tuple(min(side, n) for n in self.shape)
        starts = tuple(rng.integers(0, n - s + 1) for n, s in zip(self.shape, shape))
        pitch = tuple(e / n for e, n in zip(self.extent_zyx, self.shape))
        center = tuple(c + (a + s / 2 - n / 2) * p
                       for c, n, a, s, p in zip(self.center_zyx, self.shape, starts, shape, pitch))
        extent = tuple(s * p for s, p in zip(shape, pitch))
        return VoxelGrid(shape, extent, center)


def _quaternion_rotation(quaternion):
    w, x, y, z = F.normalize(quaternion, dim=-1).unbind(-1)
    return torch.stack((
        1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w),
        2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w),
        2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y),
    ), dim=-1).reshape(-1, 3, 3)


def _covariance(scale, rotation):
    matrix = _quaternion_rotation(rotation)
    covariance = (matrix * scale.square().unsqueeze(-2)) @ matrix.transpose(-1, -2)
    precision = (matrix * scale.reciprocal().square().unsqueeze(-2)) @ matrix.transpose(-1, -2)
    return covariance, precision


def _gaussian_ray_kernel(origin, direction, length, center, precision):
    relative = center - origin
    weight = (precision * direction.unsqueeze(-2)).sum(dim=-1)
    curvature = (direction * weight).sum(dim=-1).clamp_min(1e-12)
    midpoint = (weight * relative).sum(dim=-1) / curvature
    offset = relative - direction * midpoint[..., None]
    distance_sq = (offset.unsqueeze(-1) * precision * offset.unsqueeze(-2)).sum(dim=(-1, -2))
    inverse_sqrt_two = (curvature / 2).sqrt()
    bounds = (torch.erf((length - midpoint) * inverse_sqrt_two)
              - torch.erf(-midpoint * inverse_sqrt_two)) / 2
    return bounds * torch.exp(-distance_sq.clamp_min(0) / 2) * (2 * math.pi / curvature).sqrt()


def gaussian_line_integrals(origins, directions, lengths, centers, precision, amplitudes, chunk=1024):
    """Finite-segment analytic Beer–Lambert line integrals for anisotropic Gaussians."""
    output = []
    for lo in range(0, len(origins), chunk):
        sl = slice(lo, lo + chunk)
        value = _gaussian_ray_kernel(origins[sl, None, :], directions[sl, None, :],
                                     lengths[sl, None], centers, precision)
        output.append(value @ amplitudes)
    return torch.cat(output)


def _splat_pairs(center, radius, shape):
    """Sparse primitive and grid-cell pairs covering each detached support box."""
    with torch.no_grad():
        limit = torch.as_tensor(shape, device=center.device)
        left = (center - radius).ceil().long().maximum(torch.zeros_like(limit)).minimum(limit)
        right = ((center + radius).floor().long() + 1).maximum(left).minimum(limit)
        span = right - left
        counts = span.prod(dim=-1)
        indices = torch.repeat_interleave(torch.arange(len(center), device=center.device), counts)
        if indices.numel() == 0:
            return indices, left[:0]
        offset = torch.arange(len(indices), device=center.device) - (counts.cumsum(0) - counts)[indices]
        steps = []
        for width in span[indices].T:
            steps.append(offset % width)
            offset = torch.div(offset, width, rounding_mode="floor")
        return indices, left[indices] + torch.stack(steps, dim=-1)


def _inv_softplus(value):
    value = value.clamp_min(1e-10)
    return value + torch.log(-torch.expm1(-value))


def _local_voxel_batches(center, precision, radius, low, pitch, shape):
    nx, ny, nz = shape[::-1]
    coordinates = (center - low) / pitch - 0.5
    # Limit the number of primitive/voxel pairs resident per iteration.
    estimated = (2 * radius + 1).minimum(center.new_tensor((nx, ny, nz))).prod(dim=-1)
    block = max(1, min(256, int(300000 / max(1, estimated.amax().item()))))
    for start in range(0, len(center), block):
        sl = slice(start, start + block)
        source, ijk = _splat_pairs(coordinates[sl], radius[sl], (nx, ny, nz))
        x, y, z = ijk.T
        source += start
        diff = (ijk - coordinates[source]) * pitch
        derivative = (precision[source] @ diff[..., None]).squeeze(-1)
        value = (torch.sum(derivative * diff, dim=-1) * -0.5).clamp_max(0.).exp()
        yield source, x + nx * (y + ny * z), diff, derivative, value


class _VoxelSplat(torch.autograd.Function):
    @staticmethod
    def forward(ctx, center, precision, amplitude, radius, low, pitch, shape):
        ctx.save_for_backward(center, precision, amplitude, radius, low, pitch)
        ctx.shape = shape
        value = center.new_zeros((math.prod(shape), amplitude.shape[1]))
        for source, index, _, _, response in _local_voxel_batches(center, precision, radius, low, pitch, shape):
            value.index_add_(0, index, response[:, None] * amplitude[source])
        return value.T.reshape(-1, *shape)

    @staticmethod
    def backward(ctx, gradient):
        center, precision, amplitude, radius, low, pitch = ctx.saved_tensors
        gradient = gradient.reshape(len(amplitude[0]), -1).T
        d_center, d_precision, d_amplitude = (torch.zeros_like(x) for x in (center, precision, amplitude))
        for source, index, diff, derivative, response in _local_voxel_batches(
                center, precision, radius, low, pitch, ctx.shape):
            local = gradient[index] * response[:, None]
            effect = (local * amplitude[source]).sum(dim=-1)
            d_amplitude.index_add_(0, source, local)
            d_center.index_add_(0, source, effect[:, None] * derivative)
            d_precision.index_add_(0, source, -0.5 * effect[:, None, None] * (diff[:, None] * diff[..., None]))
        return d_center, d_precision, d_amplitude, None, None, None, None


class RadiativeGaussians(nn.Module):
    def __init__(self, centers, scale, density, signed=False, support_sigma=3.5):
        super().__init__()
        self.signed = signed
        self.support_sigma = support_sigma
        rotation = centers.new_zeros(len(centers), 4)
        rotation[:, 0] = 1
        self.xyz = nn.Parameter(centers)
        self.log_scale = nn.Parameter(scale.log())
        self.rotation = nn.Parameter(rotation)
        self.density = nn.Parameter(density if signed else _inv_softplus(density))

    def properties(self):
        density = self.density if self.signed else F.softplus(self.density)
        return self.xyz, self.log_scale.clamp(-6., 6.).exp(), self.rotation, density

    def volume(self, grid, fields=None):
        center, scale, rotation, amplitude = self.properties() if fields is None else fields
        scalar = amplitude.ndim == 1
        amplitude = amplitude[:, None] if scalar else amplitude
        cov, inv = _covariance(scale, rotation)
        lower, _, pitch = grid.scales(center)
        radii = self.support_sigma * cov.diagonal(dim1=-2, dim2=-1).sqrt() / pitch
        result = _VoxelSplat.apply(center, inv, amplitude, radii.detach(), lower, pitch, grid.shape)
        return result[0] if scalar else result

    @torch.no_grad()
    def adapt(self, optimizer, grad_threshold, prune_threshold, split_scale, maximum):
        if self.xyz.grad is None and grad_threshold > 0:
            return
        xyz, scale, rotation, amplitude = self.properties()
        activity = amplitude.abs().amax(dim=-1) if amplitude.ndim > 1 else amplitude.abs()
        kept = torch.where(activity >= prune_threshold)[0]
        if not len(kept):
            kept = activity.argmax().reshape(1)
        gradient = (self.xyz.grad.norm(dim=-1) if self.xyz.grad is not None
                    else torch.zeros_like(activity))
        budget = max(0, min(maximum - len(kept), max(1, len(kept) // 10)))
        candidates = kept[gradient[kept] >= grad_threshold]
        parents = candidates[gradient[candidates].argsort(descending=True)[:budget]]
        if len(kept) == len(xyz) and not len(parents):
            return
        all_rows = torch.cat((kept, parents))
        copy_flags = torch.isin(all_rows, parents)
        split_flags = copy_flags & (scale[all_rows].amax(dim=-1) > split_scale)
        child_flags = torch.arange(len(all_rows), device=xyz.device) >= len(kept)
        long_axis = scale[all_rows].argmax(dim=-1, keepdim=True)
        basis = _quaternion_rotation(rotation[all_rows])
        axis = torch.gather(basis, 2, long_axis[:, None, :].expand(-1, 3, -1)).squeeze(-1)
        step = scale[all_rows].gather(1, long_axis) * axis * 0.45
        xyz_new = xyz[all_rows] + step * split_flags[:, None] * (2 * child_flags[:, None] - 1)
        shrink = torch.ones_like(scale[all_rows])
        shrink.scatter_(1, long_axis, (0.8 ** split_flags.float())[:, None])
        factor = 0.5 ** copy_flags.float()
        density_new = amplitude[all_rows] * (factor[:, None] if amplitude.ndim > 1 else factor)
        values = {
            "xyz": xyz_new, "log_scale": (scale[all_rows] * shrink).log(), "rotation": rotation[all_rows],
            "density": density_new if self.signed else _inv_softplus(density_new),
        }
        for name, value in values.items():
            previous = getattr(self, name)
            current = nn.Parameter(value)
            setattr(self, name, current)
            for group in optimizer.param_groups:
                group["params"] = [current if param is previous else param for param in group["params"]]
            state = optimizer.state.pop(previous, None)
            if state is None:
                continue
            migrated = {}
            for key, data in state.items():
                if torch.is_tensor(data) and data.shape == previous.shape:
                    data = data[all_rows].clone()
                    data[child_flags] = 0
                migrated[key] = data
            optimizer.state[current] = migrated


def _detector_shape(case):
    return tuple(case.geometry.get("nDetector", case.geometry.get("nDetector_vu")))


@dataclass(frozen=True)
class Detector:
    origin: torch.Tensor
    pixel_zero: torch.Tensor
    step_u: torch.Tensor
    step_v: torch.Tensor
    shape: tuple[int, int]

    @classmethod
    def from_view(cls, case, view, device):
        shape = _detector_shape(case)
        height, width = shape
        if min(shape) < 2:
            raise ValueError("A cone-beam detector must have at least two rows and columns")
        pixels = np.array([[0, 0], [0, width - 1], [height - 1, 0]], dtype=np.int64)
        origin, direction, length = case.rays([view], pixels_vu=pixels, device=device)
        position = origin[0] + direction[0] * length[0, :, None]
        return cls(origin[0, 0], position[0], (position[1] - position[0]) / (width - 1),
                   (position[2] - position[0]) / (height - 1), shape)

    @property
    def normal(self):
        cross = torch.cross(self.step_u, self.step_v, dim=-1)
        normal = F.normalize(cross, dim=0)
        return normal * torch.sign((self.pixel_zero - self.origin) @ normal)

    def subwindow(self, v, u, h, w):
        return Detector(self.origin, self.pixel_zero + v * self.step_v + u * self.step_u,
                        self.step_u, self.step_v, (h, w))

    def stride(self, stride):
        return Detector(self.origin, self.pixel_zero, self.step_u * stride, self.step_v * stride,
                        tuple((n + stride - 1) // stride for n in self.shape))

    def rotate(self, radians):
        c, s = math.cos(radians), math.sin(radians)
        r = self.origin.new_tensor([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
        return Detector(r @ self.origin, r @ self.pixel_zero, r @ self.step_u, r @ self.step_v, self.shape)

    def rays(self, v=None, u=None):
        if v is None:
            values = [torch.arange(n, device=self.origin.device) for n in self.shape]
            v, u = (i.reshape(-1) for i in torch.meshgrid(*values, indexing="ij"))
        end = self.pixel_zero + u[..., None] * self.step_u + v[..., None] * self.step_v
        relative = end - self.origin
        length = torch.linalg.vector_norm(relative, dim=-1)
        return self.origin, relative / length[..., None], length

    def coordinates(self, point):
        normal = self.normal
        separation = self.pixel_zero - self.origin
        distance = separation @ normal
        delta = point - self.origin
        depth = delta @ normal
        safe_depth = depth.clamp_min(1e-4)
        basis = torch.stack((self.step_u, self.step_v), dim=0)
        basis = basis / basis.square().sum(dim=-1, keepdim=True)
        ray = distance / safe_depth
        coords_uv = (delta * ray[..., None] - separation) @ basis.T
        jacobian = ray[..., None, None] * (
            basis - ((delta @ basis.T) / safe_depth[..., None])[..., None] * normal
        )
        return coords_uv, depth, jacobian


def _ray_splat_value(detector, source, pixel, center, precision, amplitude):
    u, v = pixel.T
    origin, rays, lengths = detector.rays(v, u)
    response = _gaussian_ray_kernel(origin, rays, lengths, center[source], precision[source])
    return response * amplitude[source]


def _detector_blocks(detector, center, radius):
    nv, nu = detector.shape
    estimated = (2 * radius + 1).minimum(center.new_tensor((nu, nv))).prod(dim=-1)
    block = max(1, min(256, int(300000 / max(1, estimated.amax().item()))))
    for start in range(0, len(center), block):
        yield slice(start, start + block)


class _RaySplat(torch.autograd.Function):
    @staticmethod
    def forward(ctx, center, precision, density, q, radius, active, detector):
        ctx.save_for_backward(center, precision, density, q, radius, active)
        ctx.detector = detector
        nv, nu = detector.shape
        image = center.new_zeros(nv * nu)
        for sl in _detector_blocks(detector, center, radius):
            source, pixel = _splat_pairs(q[sl], radius[sl], (nu, nv))
            u, v = pixel.T
            valid = active[sl][source]
            source, pixel = source[valid], pixel[valid]
            value = _ray_splat_value(detector, source, pixel, center[sl], precision[sl], density[sl])
            image.index_add_(0, (u + nu*v)[valid], value)
        return image.reshape(nv, nu)

    @staticmethod
    def backward(ctx, gradient):
        center, precision, density, q, radius, active = ctx.saved_tensors
        detector = ctx.detector
        nv, nu = detector.shape
        params = (center, precision, density)
        result = [torch.zeros_like(value) for value in params]
        for sl in _detector_blocks(detector, center, radius):
            source, pixel = _splat_pairs(q[sl], radius[sl], (nu, nv))
            valid = active[sl][source]
            source, pixel = source[valid], pixel[valid]
            if not source.numel():
                continue
            u, v = pixel.T
            with torch.enable_grad():
                local = tuple(value[sl].detach().requires_grad_(True) for value in params)
                prediction = _ray_splat_value(detector, source, pixel, *local)
                local_grad = torch.autograd.grad(prediction, local, gradient[v, u])
            for full, update in zip(result, local_grad):
                full[sl] = update
        return *result, None, None, None, None


def _rasterize(cloud, detector, fields=None):
    # Perspective support from the projected covariance, with finite integrals
    # evaluated on the actual source-to-pixel rays inside that support.
    center, scale, rotation, amplitude = cloud.properties() if fields is None else fields
    cov, inv = _covariance(scale, rotation)
    with torch.no_grad():
        q, depth, jac = detector.coordinates(center)
        cov_2d = jac @ cov @ jac.transpose(-1, -2)
        radius = cloud.support_sigma * cov_2d.diagonal(dim1=-2, dim2=-1).clamp_min(0).sqrt()
    return _RaySplat.apply(center, inv, amplitude, q, radius, depth > 0, detector)


def _voxel_project(volume, grid, detector, dosage=1.0):
    shape = detector.shape
    low, extent, pitch = grid.scales(volume)
    step = min(pitch.tolist()) / dosage
    maximum = int(math.ceil(torch.linalg.vector_norm(extent).item() / step))
    all_origins, all_directions, all_lengths = detector.rays()
    projections = []
    upper = low + extent
    for direction, length in zip(all_directions.split(2048), all_lengths.split(2048)):
        zero = direction.abs() < 1e-9
        divisor = torch.where(zero, torch.ones_like(direction), direction)
        t0, t1 = (low - all_origins) / divisor, (upper - all_origins) / divisor
        near_axis = torch.where(zero, -torch.inf, torch.minimum(t0, t1))
        far_axis = torch.where(zero, torch.inf, torch.maximum(t0, t1))
        near = near_axis.amax(dim=-1).clamp_min(0.)
        far = torch.minimum(far_axis.amin(dim=-1), length)
        valid = (~(zero & ((all_origins < low) | (all_origins > upper))).any(dim=-1)) & (far > near)
        segment = torch.where(valid, far - near, 0.)
        count = (segment / step).ceil().clamp_min(1.)
        delta = segment / count
        sample = torch.arange(maximum, device=volume.device, dtype=volume.dtype)
        t = near[:, None] + delta[:, None] * (sample + 0.5)
        xyz = all_origins + t[..., None] * direction[:, None]
        normalized = (xyz - low) / extent * 2 - 1
        sample_values = F.grid_sample(volume[None, None], normalized[None, None],
                                      padding_mode="border", align_corners=False)[0, 0, 0]
        projections.append((sample_values * (sample < count[:, None])).sum(-1) * delta)
    return torch.cat(projections).reshape(shape)


def _warp(reference, displacement, grid, sample_grid=None):
    low, extent, _ = grid.scales(reference)
    points = (grid if sample_grid is None else sample_grid).points(reference)
    xyz = ((points + displacement.movedim(0, -1) - low) / extent) * 2 - 1
    return F.grid_sample(reference[None, None], xyz[None], padding_mode="zeros", align_corners=False)[0, 0]


def _ssim_loss(prediction, target, signal_scale):
    size = min(11, *target.shape[-2:])
    size -= (size + 1) % 2
    sigma = 1.5
    coords = torch.arange(size, device=target.device, dtype=target.dtype) - size // 2
    weights = torch.softmax(-coords.square() / (2 * sigma**2), dim=0)
    kernel = (weights[:, None] * weights[None, :])[None, None]
    pred, true = prediction / signal_scale, target / signal_scale
    both = torch.stack((pred, true, pred.square(), true.square(), pred * true))[:, None]
    m1, m2, s1, s2, s12 = F.conv2d(both, kernel, padding=0)[:, 0]
    c1, c2 = 0.01**2, 0.03**2
    var1, var2 = (s1 - m1.square()).clamp_min(0), (s2 - m2.square()).clamp_min(0)
    covariance = s12 - m1 * m2
    ssim = ((2*m1*m2 + c1) * (2*covariance + c2)) / ((m1.square() + m2.square() + c1) * (var1 + var2 + c2))
    return 1 - ssim.mean()


def _tv(volume):
    return sum(volume.diff(dim=d).abs().mean() for d in range(-3, 0) if volume.shape[d] > 1)


def _isotropic_tv(volume):
    if min(volume.shape) < 2:
        return _tv(volume)
    base = volume[:-1, :-1, :-1]
    terms = (volume[1:, :-1, :-1] - base, volume[:-1, 1:, :-1] - base, volume[:-1, :-1, 1:] - base)
    return (sum(value.square() for value in terms) + 1e-12).sqrt().mean()



def _fit_grid(case, requested):
    if requested is None:
        return VoxelGrid.from_case(case)
    dims = tuple(min(int(requested), n) for n in case.output_shape_zyx)
    return VoxelGrid.from_case(case, dims)


def _initial_fdk(case, grid, detectors, device, backend):
    if backend == "tigre" or (backend == "auto" and torch.device(device).type == "cuda" and hasattr(case, "initial_fdk")):
        volume = case.initial_fdk(shape_zyx=grid.shape)
        return torch.as_tensor(volume, device=device, dtype=torch.float32).clamp_min(0)
    points = grid.points(detectors[0].origin).reshape(-1, 3)
    result = points.new_zeros(len(points))
    # Flat-panel FDK with a zero-padded Ram–Lak filter. The project adapter
    # supplies TIGRE on full RSTAR acquisitions, including its half-fan handling.
    angles = np.unwrap(np.asarray(case.angles_rad))
    if len(angles) <= 2:
        widths = np.full(len(angles), 2 * math.pi / len(angles))
    else:
        gaps = np.abs(np.diff(angles))
        seam = max(0, 2 * math.pi - abs(angles[-1] - angles[0]))
        if seam <= 3 * np.median(gaps):
            widths = (np.r_[seam, gaps] + np.r_[gaps, seam]) / 2
        else:
            widths = (np.r_[0, gaps] + np.r_[gaps, 0]) / 2
    for index, camera in enumerate(detectors):
        projection = torch.as_tensor(case.read_views([index])[0], device=device, dtype=points.dtype)
        _, _, lengths = camera.rays()
        focus = (camera.pixel_zero - camera.origin) @ camera.normal
        weights = focus / lengths.reshape(camera.shape)
        nfft = 1 << int(math.ceil(math.log2(2 * camera.shape[1])))
        frequencies = torch.fft.rfftfreq(nfft, torch.linalg.vector_norm(camera.step_u).item(),
                                        device=device)
        filtered = torch.fft.irfft(torch.fft.rfft(projection * weights, n=nfft) * frequencies,
                                   n=nfft)[..., :camera.shape[1]]
        origin_depth = (-camera.origin) @ camera.normal
        for lo in range(0, len(points), 2**17):
            sl = slice(lo, lo + 2**17)
            uv, depth, _ = camera.coordinates(points[sl])
            nv, nu = camera.shape
            coordinates = 2 * (uv + 0.5) / uv.new_tensor([nu, nv]) - 1
            image = F.grid_sample(filtered[None, None], coordinates[None, None],
                                  align_corners=False)[0, 0, 0]
            cone_weight = origin_depth * focus / depth.clamp_min(1e-4).square()
            result[sl] += torch.where(depth > 0, image * cone_weight, 0) * (widths[index] / 2)
    return result.reshape(grid.shape).clamp_min(0)


def _iterations_initial(case, grid, cameras, stride, cgls_steps, asd_steps, device):
    if stride == 1 and torch.device(device).type == "cuda" and "DSO" in case.geometry:
        from tigre.algorithms import cgls
        from tigre.algorithms.pocs_algorithms import ASD_POCS

        from .acquisition import _gpu_ids, _sized_geometry, tigre_geometry

        geometry = tigre_geometry(_sized_geometry(case.geometry, grid.shape))
        measured = case.read_views()
        gpuids = _gpu_ids(torch.device(device))
        settings = {"gpuids": gpuids, "verbose": False}
        initial = (cgls(measured, geometry, case.angles_rad, cgls_steps, **settings)
                   if cgls_steps else np.zeros(grid.shape, dtype=np.float32))
        if asd_steps:
            class CircularASDPOCS(ASD_POCS):
                def art_data_minimizing(self):
                    # TIGRE's subset implementation leaves per-view COR
                    # unsliced. Slice its full pose with the projection.
                    subset = copy(self.geo)
                    pose = ("offOrigin", "offDetector", "rotDetector", "DSD", "DSO", "COR")
                    for index, angle in enumerate(self.angleblocks):
                        row = np.atleast_1d(self.angle_index[index])
                        for key in pose:
                            values = np.asarray(getattr(self.geo, key))
                            setattr(subset, key, values[row] if values.ndim else values)
                        self.update_image(subset, np.asarray(angle, dtype=np.float32).reshape(1, -1), index)
                        if self.noneg:
                            self.res.clip(min=0, out=self.res)

                def minimizeTV(self, volume, step):
                    # Keep the same ASD step controller and use torch for TV;
                    # some TIGRE CUDA builds reject the minTV launch.
                    current = torch.as_tensor(volume, device=device, dtype=torch.float32)
                    for _ in range(self.numiter_tv):
                        with torch.enable_grad():
                            v = current.detach().requires_grad_(True)
                            g = torch.autograd.grad(_isotropic_tv(v), v)[0]
                        current = (current - float(step) * g / g.norm().clamp_min(1e-12)).clamp_min(0.)
                    return np.ascontiguousarray(current.cpu().numpy())

            asd = CircularASDPOCS(measured, geometry, case.angles_rad, asd_steps,
                                  init=np.maximum(initial, 0.), **settings)
            asd.run_main_iter()
            initial = asd.getres()
        if not np.isfinite(initial).all():
            raise FloatingPointError("Nonfinite CGLS/ASD-POCS initialization")
        return torch.as_tensor(initial, device=device, dtype=torch.float32).clamp_min(0.)
    detectors = tuple(cam.stride(stride) for cam in cameras)
    projection = [torch.as_tensor(case.read_views([i])[0, ::stride, ::stride],
                                  device=device, dtype=torch.float32) for i in range(len(detectors))]
    x = torch.zeros(grid.shape, device=device)

    @torch.no_grad()
    def project(v):
        return [_voxel_project(v, grid, cam) for cam in detectors]

    def adjoint(p):
        with torch.enable_grad():
            v = torch.zeros_like(x, requires_grad=True)
            accum = torch.zeros_like(x)
            for cam, data in zip(detectors, p):
                prediction = _voxel_project(v, grid, cam)
                accum += torch.autograd.grad(prediction, v, data)[0]
        return accum

    def norm(parts):
        return sum(value.square().sum() for value in parts)

    r = projection
    s = adjoint(r)
    direction = s
    gamma = s.square().sum()
    for _ in range(cgls_steps):
        q = project(direction)
        ratio = gamma / norm(q).clamp_min(1e-20)
        x = x + ratio * direction
        r = [r_i - ratio * q_i for r_i, q_i in zip(r, q)]
        s = adjoint(r)
        updated_gamma = s.square().sum()
        direction = s + (updated_gamma / gamma.clamp_min(1e-20)) * direction
        gamma = updated_gamma
    x = x.clamp_min(0.)
    if not asd_steps:
        return x
    row_sums = project(torch.ones_like(x))
    relaxation = 0.35
    step_tv = None
    target_tolerance = 0.02 * norm(projection).sqrt()
    for _ in range(asd_steps):
        start = x
        # Each view is one ordered subset of the POCS data projection.
        for cam, target, rows in zip(detectors, projection, row_sums):
            with torch.enable_grad():
                v = x.detach().requires_grad_(True)
                integral = _voxel_project(v, grid, cam)
                remainder = (target - integral.detach()) / rows.clamp_min(1e-6)
                cols = torch.autograd.grad(integral.sum(), v, retain_graph=True)[0]
                correction = torch.autograd.grad(integral, v, remainder)[0]
            x = (x + relaxation * correction / cols.clamp_min(1e-6)).clamp_min(0.)
        update = (x - start).norm()
        if not update.isfinite() or update < 1e-12:
            break
        residual = norm([target - current for target, current in zip(projection, project(x))]).sqrt()
        if step_tv is None:
            step_tv = 0.2 * update
        before_tv = x
        for _ in range(3):
            with torch.enable_grad():
                pending = x.detach().requires_grad_(True)
                g = torch.autograd.grad(_isotropic_tv(pending), pending)[0]
            x = (x - step_tv * g / g.norm().clamp_min(1e-12)).clamp_min(0.)
        if (x - before_tv).norm() > 0.95 * update and residual > target_tolerance:
            step_tv *= 0.95
        relaxation *= 0.95
    return x


def _initial_cloud(volume, grid, count, rng, spacing_ratio):
    # Use one point per regularly thinned voxel cell before filling remaining
    # bright cells. The line-integral stage subsequently adapts Gaussian density.
    positive = torch.nonzero(volume.flatten() > volume.amax() * 0.015, as_tuple=False).flatten()
    if not len(positive):
        positive = torch.arange(volume.numel(), device=volume.device)
    z, y, x = grid.shape
    if len(positive) > count:
        stride = max(1, round((volume.numel() / count)**(1./3.)))
        z_coord, y_coord, x_coord = positive // (x*y), (positive // x) % y, positive % x
        lattice = ((z_coord % stride == stride // 2) & (y_coord % stride == stride // 2)
                   & (x_coord % stride == stride // 2))
        spatial, remaining = positive[lattice], positive[~lattice]
        if len(spatial) > count:
            rows = torch.as_tensor(rng.choice(len(spatial), count, replace=False), device=volume.device)
            positive = spatial[rows]
        else:
            rows = torch.as_tensor(rng.choice(len(remaining), count-len(spatial), replace=False), device=volume.device)
            positive = torch.cat((spatial, remaining[rows]))
    ix, iy, iz = positive % x, (positive // x) % y, positive // (x * y)
    coords = torch.stack((ix, iy, iz), dim=-1).to(volume.dtype)
    low, extent, pitch = grid.scales(volume)
    centers = low + (coords + 0.5) * pitch
    # Grid-cell coverage determines initial covariance. Convert voxel signal
    # to Gaussian peak using the corresponding local overlap integral.
    occupancy = (volume.numel() / len(positive))**(1./3.)
    voxel_scale = pitch * max(0.5, occupancy * spacing_ratio)
    scales = voxel_scale.expand_as(centers).clone()
    normalizer = (2 * math.pi)**1.5 * (voxel_scale / pitch).prod() / occupancy**3
    values = (volume.flatten()[positive] / normalizer).clamp_min(1e-5)
    return RadiativeGaussians(centers, scales, values)


def _training_data(case, index, detector, size, rng, device):
    nv, nu = detector.shape
    image = torch.as_tensor(case.read_views([index])[0], device=device, dtype=torch.float32)
    if size is None:
        return detector, image
    h, w = min(size, nv), min(size, nu)
    v, u = int(rng.integers(nv - h + 1)), int(rng.integers(nu - w + 1))
    return detector.subwindow(v, u, h, w), image[v:v + h, u:u + w]


class HashEncoding(nn.Module):
    def __init__(self, dimensions, levels, features, table_size):
        super().__init__()
        self.levels = tuple(levels)
        self.tables = nn.ParameterList(nn.Parameter(torch.empty(table_size, features).uniform_(-1e-3, 1e-3))
                                       for _ in levels)
        orthants = torch.arange(2**dimensions)[:, None] >> torch.arange(dimensions)[None, :]
        self.register_buffer("corners", orthants & 1)
        self.register_buffer("primes", torch.as_tensor([1, 2654435761, 805459861, 3674653429][:dimensions]))

    def forward(self, points):
        outputs = []
        for resolution, table in zip(self.levels, self.tables):
            encoded = points * resolution
            cell = encoded.floor().long()
            f = encoded - cell
            vertices = cell[..., None, :] + self.corners
            idx = vertices * self.primes
            hashes = idx[..., 0]
            for axis in range(1, idx.shape[-1]):
                hashes = torch.bitwise_xor(hashes, idx[..., axis])
            weights = torch.where(self.corners.bool(), f[..., None, :], 1 - f[..., None, :]).prod(dim=-1)
            outputs.append((table[hashes.remainder(len(table))] * weights[..., None]).sum(dim=-2))
        return torch.cat(outputs, dim=-1)


class ResidualFlow(nn.Module):
    """ResFields-style linear layers with low-rank time-varying residual weights."""
    def __init__(self, width, rank, knots):
        super().__init__()
        sizes = (3, width, width, 3)
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(sizes[:-1], sizes[1:]))
        self.banks = nn.ParameterList(nn.Parameter(torch.empty(rank, b, a).normal_(0, 0.01))
                                      for a, b in zip(sizes[:-1], sizes[1:]))
        self.time_factors = nn.Parameter(torch.zeros(len(self.layers), knots, rank))
        nn.init.normal_(self.layers[-1].weight, std=1e-4)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, features, t):
        coord = t.clamp(0, 1) * (self.time_factors.shape[1] - 1)
        lower = coord.floor().long()
        upper = (lower + 1).clamp_max(self.time_factors.shape[1] - 1)
        mix = torch.lerp(self.time_factors[:, lower], self.time_factors[:, upper], coord - lower)
        value = features
        for i, (layer, bank) in enumerate(zip(self.layers, self.banks)):
            residual = torch.einsum("r,roi->oi", mix[i], bank)
            value = F.linear(value, layer.weight + residual, layer.bias)
            if i + 1 < len(self.layers):
                value = F.relu(value)
        return value


class TGDeformation(nn.Module):
    def __init__(self, config, available_times):
        super().__init__()
        self.dynamic = config.dynamic
        self.window = config.attention_window
        self.hash = HashEncoding(4 if self.dynamic else 3, config.hash_levels,
                                 config.hash_features, config.hash_table_size)
        dim = len(config.hash_levels) * config.hash_features
        if self.dynamic:
            self.query, self.key, self.value = (nn.Linear(dim, dim, bias=False) for _ in range(3))
            self.flow = ResidualFlow(config.field_width, config.flow_rank, config.flow_knots)
        self.heads = nn.ModuleList(nn.Sequential(nn.Linear(dim, config.field_width), nn.ReLU(),
                                                 nn.Linear(config.field_width, output))
                                   for output in (3, 4, 3, 1))
        for head in self.heads:
            nn.init.normal_(head[-1].weight, std=1e-4)
            nn.init.zeros_(head[-1].bias)
        self.register_buffer("times", torch.as_tensor(np.sort(np.unique(available_times)), dtype=torch.float32))

    def _context(self, xyz, time):
        if not self.dynamic:
            return self.hash(xyz)
        original = (self.times - time).abs()
        if int(self.window) <= 1:
            times = time[None]
        else:
            candidates = original.masked_fill(original < 1e-7, float("inf"))
            indexes = candidates.argsort()[:self.window - 1]
            times = torch.cat((time[None], self.times[indexes]))
        broadcast = times.expand(len(xyz), -1)
        points = torch.cat((xyz[:, None, :].expand(-1, len(times), -1), broadcast[..., None]), dim=-1)
        encoded = self.hash(points)
        queries, keys = self.query(encoded[:, :1]), self.key(encoded)
        attention = (queries @ keys.transpose(-2, -1) / math.sqrt(keys.shape[-1])).softmax(dim=-1)
        return (encoded[:, :1] + attention @ self.value(encoded))[:, 0]

    def forward(self, cloud, grid, time):
        xyz, scale, rotation, density = cloud.properties()
        low, extent, _ = grid.scales(xyz)
        features = self._context((xyz - low) / extent, time)
        offset, rot, size, rho = (head(features) for head in self.heads)
        xyz = xyz + offset * extent
        if self.dynamic:
            xyz = xyz + self.flow((xyz - low) / extent, time) * extent
        scale = (scale + size).clamp(0.002, float(max(grid.extent_zyx)))
        return xyz, scale, rotation + rot, (density + rho[:, 0] * 0.01).clamp_min(1e-10)



@dataclass(frozen=True)
class TGFieldConfig:
    """Paper iteration/weight settings, with explicit overrides for unreported details."""
    dynamic: bool = True
    iterations: int = 30000
    warmup_iterations: int = 5000
    cgls_iterations: int = 12
    asd_pocs_iterations: int = 8
    init_size: Optional[int] = 96
    init_detector_stride: int = 1
    initial_points: int = 50000
    max_points: int = 250000
    spacing_ratio: float = 0.63
    detector_patch: Optional[int] = None
    tv_cube: int = 32
    ssim_weight: float = 0.25
    tv_weight: float = 0.05
    semantic_weight: float = 0.1
    semantic_side_deg: float = 15.
    semantic_crop: int = 32
    dino_model: str = "dino_vits16"
    dino_repository: Optional[str] = None
    dino_weights: Optional[str] = None
    hash_levels: tuple[int, ...] = (8, 12, 20, 32, 56, 96)
    hash_table_size: int = 32768
    hash_features: int = 2
    field_width: int = 64
    attention_window: int = 3
    flow_rank: int = 4
    flow_knots: int = 16
    lr_position: float = 2e-4
    lr_density: float = 1e-2
    lr_scale: float = 5e-3
    lr_rotation: float = 1e-3
    lr_encoder: float = 2e-3
    lr_decoder: float = 2e-4
    densify_every: int = 100
    densify_after: int = 500
    densify_until: int = 15000
    grad_threshold: float = 2e-5
    prune_threshold: float = 1e-7
    seed: int = 2026
    evaluate_every: int = 0

    @classmethod
    def fast(cls):
        return cls(iterations=12, warmup_iterations=4, cgls_iterations=3, asd_pocs_iterations=1,
                   init_size=24, init_detector_stride=2, initial_points=160, max_points=256,
                   detector_patch=24, tv_cube=6, semantic_weight=0., hash_levels=(4, 8),
                   hash_table_size=128, field_width=16, flow_rank=2, flow_knots=5,
                   densify_every=0, evaluate_every=1, lr_decoder=2e-3)


@dataclass(frozen=True)
class PMFSTGRConfig:
    """Paper settings use XCAT/full-fan stages. Use patient() for clinical settings."""
    stage_iterations: tuple[int, int, int] = (5000, 1000, 1000)
    batch_sizes: tuple[int, int, int] = (1, 32, 8)
    initial_points: int = 50000
    max_points: int = 250000
    motion_lattice: tuple[int, int, int] = (20, 22, 24)
    initial_size: Optional[int] = None
    dynamic_size: Optional[int] = None
    fdk_backend: str = "auto"
    voxel_backend: str = "auto"
    spacing_ratio: float = 0.63
    detector_patch: Optional[int] = None
    motion_encoder_size: Optional[int] = None
    motion_encoder_stride: tuple[int, ...] = (2, 2, 2, 2, 2, 2)
    tv_cube: int = 32
    ssim_weight: float = 0.25
    tv_weight: float = 0.05
    normality_weight: float = 1.
    motion_scale_mm: float = 8.
    lr_position: float = 2e-4
    lr_density: float = 1e-2
    lr_scale: float = 5e-3
    lr_rotation: float = 1e-3
    lr_motion: float = 1e-3
    lr_encoder: float = 1e-3
    densify_every: int = 100
    densify_after: int = 500
    grad_threshold: float = 2e-5
    prune_threshold: float = 1e-7
    seed: int = 2026
    evaluate_every: int = 0

    @classmethod
    def patient(cls, half_fan=False):
        return cls(initial_points=100000, stage_iterations=(5000, 2000 if half_fan else 1000, 1000))

    @classmethod
    def fast(cls):
        return cls(stage_iterations=(6, 3, 3), batch_sizes=(1, 2, 2),
                   initial_points=160, max_points=256, motion_lattice=(3, 4, 5),
                   initial_size=24, dynamic_size=24, detector_patch=24, motion_encoder_size=32,
                   motion_encoder_stride=(2, 2, 2, 1, 1, 1), tv_cube=6,
                   densify_every=0, evaluate_every=1)


def _parameter_groups(cloud, config, grid):
    return [
        {"params": [cloud.xyz], "lr": config.lr_position * (max(grid.extent_zyx) / 2)},
        {"params": [cloud.density], "lr": config.lr_density},
        {"params": [cloud.log_scale], "lr": config.lr_scale},
        {"params": [cloud.rotation], "lr": config.lr_rotation},
    ]


def _signal_range(case, device):
    rows = np.linspace(0, len(case.angles_rad) - 1, min(8, len(case.angles_rad))).astype(int)
    values = case.read_views(rows)
    return torch.as_tensor(max(1e-5, np.percentile(values, 99.5)), device=device, dtype=torch.float32)


def _adapt_cloud(cloud, optimizer, config, step, grid):
    if not config.densify_every or (step % config.densify_every) or step < config.densify_after:
        return
    threshold = 2 * max(e/n for e, n in zip(grid.extent_zyx, grid.shape))
    cloud.adapt(optimizer, config.grad_threshold, config.prune_threshold, threshold, config.max_points)


def _load_dino(config, device):
    entry = config.dino_model
    weights = Path(config.dino_weights).expanduser() if config.dino_weights else None
    if weights is None and config.dino_repository is None and entry == "dino_vits16":
        cache = Path.home() / ".cache" / "huggingface" / "hub" / "models--timm--vit_small_patch16_224.dino"
        weights = next(iter(sorted(cache.glob("snapshots/*/model.safetensors"))), None)
    if weights is not None and weights.suffix == ".safetensors":
        import timm
        from safetensors.torch import load_file

        backbones = {"dino_vits16": "vit_small_patch16_224.dino",
                     "dino_vitb16": "vit_base_patch16_224.dino"}
        model = timm.create_model(backbones[entry], pretrained=False, num_classes=0)
        state = load_file(str(weights))
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing or set(unexpected) - {"head.weight", "head.bias"}:
            raise ValueError(f"DINO checkpoint differs from {entry}. Missing {missing}, unexpected {unexpected}")
        return model.to(device).eval().requires_grad_(False)
    pretrained = weights is None
    if config.dino_repository:
        model = torch.hub.load(config.dino_repository, entry, source="local", pretrained=pretrained)
    else:
        model = torch.hub.load("facebookresearch/dino:main", entry, pretrained=pretrained, trust_repo=True)
    if weights is not None:
        payload = torch.load(weights, map_location="cpu", weights_only=True)
        model.load_state_dict(payload)
    return model.to(device).eval().requires_grad_(False)


def _dino_input(value, scale):
    image = F.interpolate((value / scale).clamp(0, 1)[None, None], (224, 224),
                          mode="bilinear", align_corners=False).expand(-1, 3, -1, -1)
    mean = image.new_tensor((0.485, 0.456, 0.406))[None, :, None, None]
    std = image.new_tensor((0.229, 0.224, 0.225))[None, :, None, None]
    return (image - mean) / std


def _semantic_loss(case, view, camera, cloud, fields, encoder, cfg, scale, rng, device):
    current = camera.rotate(math.radians(cfg.semantic_side_deg) * rng.choice((-1, 1)))
    xyz, _, _, density = fields
    with torch.no_grad():
        u1, d1, _ = camera.coordinates(xyz.detach())
        u2, d2, _ = current.coordinates(xyz.detach())
        ns, nw = camera.shape
        h, w = min(cfg.semantic_crop, ns), min(cfg.semantic_crop, nw)
        bv = u1.new_tensor([w/2, h/2])
        upper = u1.new_tensor([nw - w/2, ns - h/2])
        legal = ((u1 >= bv) & (u2 >= bv) & (u1 < upper) & (u2 < upper)).all(dim=-1) & (d1 > 0) & (d2 > 0)
        idx = torch.where(legal & (density > density.detach().amax() * 0.02))[0]
        if not idx.numel():
            return density.sum() * 0
        selected = idx[int(rng.integers(len(idx)))]
        u_a, v_a = (u1[selected] - bv).round().long().tolist()
        u_b, v_b = (u2[selected] - bv).round().long().tolist()
        true = torch.as_tensor(case.read_views([view])[0, v_a:v_a+h, u_a:u_a+w],
                               device=device, dtype=density.dtype)
        features_true = F.normalize(encoder(_dino_input(true, scale)).flatten(1), dim=1)
    pseudo = _rasterize(cloud, current.subwindow(v_b, u_b, h, w), fields)
    features_rendered = F.normalize(encoder(_dino_input(pseudo, scale)).flatten(1), dim=1)
    return (features_rendered - features_true).square().sum(dim=1).mean()


class TGField(nn.Module):
    def __init__(self, case, grid, cloud, config):
        super().__init__()
        self.case = case
        self.grid = grid
        self.cloud = cloud
        self.dynamic = config.dynamic
        self.field = TGDeformation(config, np.asarray(case.phase_time))
        self.history = []
        self.refined = False

    def fields(self, time):
        if not self.refined:
            return self.cloud.properties()
        time = torch.as_tensor(time, device=self.cloud.xyz.device, dtype=self.cloud.xyz.dtype)
        return self.field(self.cloud, self.grid, time)

    @torch.no_grad()
    def render_phase(self, phase_label):
        """Render [Z,Y,X] linear attenuation in the acquisition grid."""
        selected = np.asarray(self.case.state_labels) == phase_label
        if phase_label not in self.case.phase_labels:
            raise ValueError(f"Unknown phase label {phase_label!r}")
        time = (np.asarray(self.case.phase_time)[selected].mean() if selected.any()
                else self.case.phase_value(phase_label))
        return self.render_time(time)

    @torch.no_grad()
    def render_time(self, time):
        """Render a continuous normalized respiratory time as [Z,Y,X]."""
        return self.cloud.volume(VoxelGrid.from_case(self.case), self.fields(time)).cpu().numpy()


def fit_tg_field(case, config=None, device="cpu", *, semantic_encoder=None):
    cfg = TGFieldConfig() if config is None else config
    if not 0 <= cfg.warmup_iterations <= cfg.iterations:
        raise ValueError("TG warm-up length must fall inside the training schedule")
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    full_grid = VoxelGrid.from_case(case)
    grid = _fit_grid(case, cfg.init_size)
    views = np.arange(len(case.angles_rad))
    times = np.asarray(case.phase_time)
    detectors = tuple(Detector.from_view(case, i, device) for i in views)
    initial = _iterations_initial(case, grid, detectors, cfg.init_detector_stride,
                                  cfg.cgls_iterations, cfg.asd_pocs_iterations, device)
    cloud = _initial_cloud(initial, grid, cfg.initial_points, rng, cfg.spacing_ratio)
    model = TGField(case, full_grid, cloud, cfg).to(device)
    if cfg.semantic_weight and cfg.warmup_iterations < cfg.iterations:
        semantic_encoder = (_load_dino(cfg, device) if semantic_encoder is None
                            else semantic_encoder.to(device).eval().requires_grad_(False))
    field = model.field
    decoder_parameters = [p for name, p in field.named_parameters() if not name.startswith("hash.")]
    groups = _parameter_groups(cloud, cfg, full_grid) + [
        {"params": list(field.hash.parameters()), "lr": cfg.lr_encoder},
        {"params": decoder_parameters, "lr": cfg.lr_decoder},
    ]
    optimizer = torch.optim.Adam(groups)
    start_lrs = [g["lr"] for g in groups]
    signal_scale = _signal_range(case, device)

    @torch.no_grad()
    def evaluation():
        scores = []
        for i, det in enumerate(detectors):
            obs = torch.as_tensor(case.read_views([i])[0], device=device, dtype=torch.float32)
            scores.append((_rasterize(cloud, det, model.fields(times[i])) - obs).abs().mean())
        return torch.stack(scores).mean().item()

    if cfg.evaluate_every:
        model.history.append({"step": 0, "stage": "warmup" if cfg.warmup_iterations else
                              ("dynamic" if cfg.dynamic else "static"), "evaluation_loss": evaluation()})
    for step in range(cfg.iterations):
        model.refined = step >= cfg.warmup_iterations
        optimizer.zero_grad(set_to_none=True)
        for group, lr in zip(optimizer.param_groups, start_lrs):
            group["lr"] = lr * 0.1**(step / max(1, cfg.iterations - 1))
        view = int(rng.choice(views))
        frame, obs = _training_data(case, view, detectors[view], cfg.detector_patch, rng, device)
        fields = model.fields(times[view])
        prediction = _rasterize(cloud, frame, fields)
        data_loss = (prediction - obs).abs().mean()
        ssim = _ssim_loss(prediction, obs, signal_scale) if cfg.ssim_weight else prediction.new_zeros(())
        tv = _tv(cloud.volume(full_grid.random_subvolume(cfg.tv_cube, rng), fields)) if cfg.tv_weight else prediction.new_zeros(())
        sem = (_semantic_loss(case, view, detectors[view], cloud, fields, semantic_encoder, cfg, signal_scale, rng, device)
               if semantic_encoder is not None and model.refined and cfg.semantic_weight else prediction.new_zeros(()))
        loss = data_loss + cfg.ssim_weight * ssim + cfg.tv_weight * tv + cfg.semantic_weight * sem
        loss.backward()
        optimizer.step()
        if step + 1 <= cfg.densify_until:
            _adapt_cloud(cloud, optimizer, cfg, step + 1, full_grid)
        record = {"step": step + 1, "stage": ("dynamic" if cfg.dynamic else "static") if model.refined else "warmup",
                  "loss": loss.item(), "l1": data_loss.item(), "dssim": ssim.item(),
                  "tv": tv.item(), "semantic": sem.item()}
        if cfg.evaluate_every and (step + 1) % cfg.evaluate_every == 0:
            record["evaluation_loss"] = evaluation()
        model.history.append(record)
    return model.eval()


class MotionEncoder(nn.Module):
    """The six-layer PMF-STGR projection encoder with nine Cartesian basis scores."""
    def __init__(self, detector_shape, config):
        super().__init__()
        self.resize = ((config.motion_encoder_size,) * 2 if config.motion_encoder_size else detector_shape)
        channels = (1, 2, 4, 8, 16, 32, 32)
        stride = config.motion_encoder_stride
        self.convs = nn.ModuleList(nn.Conv2d(a, b, 3, stride=s, padding=1)
                                   for a, b, s in zip(channels[:-1], channels[1:], stride))
        self.norms = nn.ModuleList(nn.BatchNorm2d(k) for k in channels[1:])
        h, w = self.resize
        for s in stride:
            h, w = (h + s - 1) // s, (w + s - 1) // s
        self.output = nn.Linear(h * w * channels[-1], 9)
        nn.init.normal_(self.output.weight, std=0.004)
        nn.init.zeros_(self.output.bias)

    def forward(self, projection):
        x = projection[:, None]
        if x.shape[-2:] != self.resize:
            x = F.interpolate(x, self.resize, mode="bilinear", align_corners=False)
        for conv, norm in zip(self.convs, self.norms):
            x = conv(x)
            if self.training and x.shape[0] * x.shape[-2] * x.shape[-1] == 1:
                x = F.batch_norm(x, norm.running_mean, norm.running_var, norm.weight, norm.bias)
            else:
                x = norm(x)
            x = F.relu(x)
        return self.output(x.flatten(1)).reshape(-1, 3, 3)


def _initialize_motion(grid, config, reference):
    low, extent, _ = grid.scales(reference)
    fields = []
    for axis_count in config.motion_lattice:
        values = (torch.arange(axis_count, device=reference.device, dtype=reference.dtype) + 0.5) / axis_count
        locations = torch.stack(torch.meshgrid(values, values, values, indexing="ij"), dim=-1).reshape(-1, 3)
        centers = low + extent * locations
        scales = (extent / axis_count * config.spacing_ratio).expand_as(centers).clone()
        for _ in range(3):
            amplitude = torch.randn(len(centers), device=reference.device, dtype=reference.dtype) * 0.1
            fields.append(RadiativeGaussians(centers.clone(), scales.clone(), amplitude, signed=True))
    return nn.ModuleList(fields)


class PMFSTGR(nn.Module):
    def __init__(self, case, grid, cloud, config, signal_scale):
        super().__init__()
        self.case, self.grid, self.cloud = case, grid, cloud
        self.motion_clouds = _initialize_motion(grid, config, cloud.xyz)
        self.encoder = MotionEncoder(_detector_shape(case), config)
        self.register_buffer("signal_scale", signal_scale)
        self.motion_scale = config.motion_scale_mm
        self.history = []
        self.phase_coefficients = {}
        self.coefficients = None

    def basis(self, grid):
        return torch.stack([cloud.volume(grid) for cloud in self.motion_clouds]).reshape(3, 3, *grid.shape)

    def displacement(self, basis, coefficient):
        # Canonical basis is basis / sqrt(N) and the matching reported motion
        # coefficient is multiplied by sqrt(N). Keeping this cancellation here
        # gives the optimizer comparable scales across the two voxel resolutions.
        return (basis * coefficient[..., None, None, None]).sum(dim=0) * self.motion_scale

    def _encode(self, projections):
        return self.encoder(projections / self.signal_scale)

    @torch.no_grad()
    def infer_coefficients(self, projection):
        """Infer nine basis scores for one measured line-integral image."""
        projection = torch.as_tensor(projection, device=self.cloud.xyz.device, dtype=self.cloud.xyz.dtype)
        if projection.ndim != 2:
            raise ValueError("A CBCT projection must have shape [V,U]")
        return self._encode(projection[None])[0]

    @torch.no_grad()
    def _export(self, coefficient, displacement_only=False):
        grid = VoxelGrid.from_case(self.case)
        reference = None if displacement_only else self.cloud.volume(grid)
        depth, height, width = grid.shape
        slab_depth = max(1, min(depth, 2**19 // (height * width)))
        dz = grid.extent_zyx[0] / depth
        volume = []
        for low in range(0, depth, slab_depth):
            count = min(slab_depth, depth-low)
            slab = VoxelGrid((count, height, width),
                             (count * dz, *grid.extent_zyx[1:]),
                             (grid.center_zyx[0] + (low + count / 2 - depth / 2) * dz,
                              *grid.center_zyx[1:]))
            motion = self.displacement(self.basis(slab), coefficient)
            if not displacement_only:
                motion = _warp(reference, motion, grid, slab)
            volume.append(motion.cpu().numpy())
        return np.concatenate(volume, axis=1 if displacement_only else 0)

    @torch.no_grad()
    def render_reference(self):
        """Render the motion-compensated reference attenuation [Z,Y,X]."""
        return self.cloud.volume(VoxelGrid.from_case(self.case)).cpu().numpy()

    def render_projection(self, projection):
        """Time-resolved volume conditioned on a physical line-integral image."""
        return self._export(self.infer_coefficients(projection))

    def render_view(self, view_index):
        """Time-resolved volume for acquisition local view index [Z,Y,X]."""
        return self._export(self.coefficients[view_index])

    def render_dvf(self, view_index):
        """Backward warp vector field in scanner XYZ mm [3,Z,Y,X]."""
        return self._export(self.coefficients[view_index], displacement_only=True)

    def render_phase(self, phase_label):
        """Volume at the mean coefficient of acquired views belonging to a phase."""
        if phase_label not in self.phase_coefficients:
            raise ValueError(f"Unknown phase label {phase_label!r}")
        return self._export(self.phase_coefficients[phase_label])


def fit_pmf_stgr(case, config=None, device="cpu"):
    cfg = PMFSTGRConfig() if config is None else config
    if len(cfg.stage_iterations) != 3 or len(cfg.batch_sizes) != 3 or min(cfg.batch_sizes) <= 0:
        raise ValueError("PMF requires three stage lengths and positive stage batch sizes")
    if any(n < 0 for n in cfg.stage_iterations) or len(cfg.motion_lattice) != 3 or min(cfg.motion_lattice) <= 0:
        raise ValueError("PMF requires nonnegative stage lengths and three motion lattices")
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    full_grid = VoxelGrid.from_case(case)
    first_grid = _fit_grid(case, cfg.initial_size)
    fine = _fit_grid(case, cfg.dynamic_size)
    coarse = VoxelGrid.from_case(case, tuple(max(2, (n + 1) // 2) for n in fine.shape))
    views = np.arange(len(case.angles_rad))
    detectors = tuple(Detector.from_view(case, i, device) for i in views)
    initial = _initial_fdk(case, first_grid, detectors, device, cfg.fdk_backend)
    cloud = _initial_cloud(initial, first_grid, cfg.initial_points, rng, cfg.spacing_ratio)
    motion_model = PMFSTGR(case, fine, cloud, cfg, _signal_range(case, device)).to(device)
    groups = _parameter_groups(cloud, cfg, full_grid) + [
        {"params": list(motion_model.encoder.parameters()), "lr": cfg.lr_encoder},
    ]
    groups.extend({"params": list(basis.parameters()), "lr": cfg.lr_motion}
                  for basis in motion_model.motion_clouds)
    optimizer = torch.optim.Adam(groups)
    use_tigre = (cfg.voxel_backend == "tigre" or
                 (cfg.voxel_backend == "auto" and torch.device(device).type == "cuda" and hasattr(case, "project")))
    if cfg.voxel_backend == "tigre" and (cfg.detector_patch is not None or not hasattr(case, "project")):
        raise ValueError("TIGRE requires the acquisition projector and the full detector")
    use_tigre &= cfg.detector_patch is None

    @torch.no_grad()
    def evaluation():
        scores = []
        for i, det in enumerate(detectors):
            obs = torch.as_tensor(case.read_views([i])[0], device=device, dtype=torch.float32)
            scores.append((_rasterize(cloud, det) - obs).abs().mean())
        return torch.stack(scores).mean().item()

    if cfg.evaluate_every:
        motion_model.history.append({"step": 0, "stage": "reference", "evaluation_loss": evaluation()})
    step = 0
    for stage, (iterations, size, grid) in enumerate(zip(cfg.stage_iterations, cfg.batch_sizes, (full_grid, coarse, fine))):
        for _ in range(iterations):
            step += 1
            optimizer.zero_grad(set_to_none=True)
            selected = rng.choice(views, min(size, len(views)), replace=False)
            tv_crop = full_grid.random_subvolume(cfg.tv_cube, rng)
            reference_tv = _tv(cloud.volume(tv_crop)) if cfg.tv_weight else cloud.density.new_zeros(())
            if stage == 0:
                view = int(selected[0])
                frame, obs = _training_data(case, view, detectors[view], cfg.detector_patch, rng, device)
                prediction = _rasterize(cloud, frame)
                l1 = (prediction - obs).abs().mean()
                ssim = _ssim_loss(prediction, obs, motion_model.signal_scale) if cfg.ssim_weight else l1.new_zeros(())
                normality = l1.new_zeros(())
                loss = l1 + cfg.ssim_weight * ssim + cfg.tv_weight * reference_tv
                loss.backward()
            else:
                projection_images = torch.as_tensor(case.read_views(selected), device=device, dtype=torch.float32)
                coefficients = motion_model._encode(projection_images)
                reference, basis = cloud.volume(grid), motion_model.basis(grid)
                normality = (basis.square().mean(dim=(-1, -2, -3)) - 1).square().mean()
                # Accumulate gradients view-by-view, then backpropagate through
                # the shared voxelized anatomy, basis clouds and encoder once.
                ref_proxy = reference.detach().requires_grad_(True)
                basis_proxy = basis.detach().requires_grad_(True)
                coeff_proxy = coefficients.detach().requires_grad_(True)
                l1, ssim = basis.new_zeros(()), basis.new_zeros(())
                for j, view in enumerate(selected):
                    frame, obs = _training_data(case, int(view), detectors[view], cfg.detector_patch, rng, device)
                    dvf = motion_model.displacement(basis_proxy, coeff_proxy[j])
                    warped = _warp(ref_proxy, dvf, grid)
                    predicted = (case.project(warped, [int(view)], backend="tigre")[0]
                                 if use_tigre else _voxel_project(warped, grid, frame))
                    l1_view = (predicted - obs).abs().mean() / len(selected)
                    ssim_view = (_ssim_loss(predicted, obs, motion_model.signal_scale) / len(selected)
                                 if cfg.ssim_weight else l1_view.new_zeros(()))
                    (l1_view + cfg.ssim_weight * ssim_view).backward()
                    l1 += l1_view.detach()
                    ssim += ssim_view.detach()
                regular = cfg.tv_weight * reference_tv + cfg.normality_weight * normality
                inputs = (reference, basis, coefficients)
                grads = (ref_proxy.grad, basis_proxy.grad, coeff_proxy.grad)
                torch.autograd.backward((*inputs, regular), (*grads, torch.ones_like(regular)))
                loss = l1 + cfg.ssim_weight * ssim + regular
            optimizer.step()
            _adapt_cloud(cloud, optimizer, cfg, step, full_grid)
            if stage:
                for basis_cloud in motion_model.motion_clouds:
                    _adapt_cloud(basis_cloud, optimizer, cfg, step, grid)
            record = {"step": step, "stage": ("reference", "coarse", "fine")[stage],
                      "loss": loss.item(), "l1": l1.item(), "dssim": ssim.item(),
                      "tv": float(reference_tv.item() if torch.is_tensor(reference_tv) else reference_tv),
                      "normality": normality.item()}
            if cfg.evaluate_every and step % cfg.evaluate_every == 0:
                record["evaluation_loss"] = evaluation()
            motion_model.history.append(record)
    motion_model.eval()
    with torch.no_grad():
        output = []
        for batch in np.array_split(views, math.ceil(len(views) / 8)):
            projections = torch.as_tensor(case.read_views(batch), device=device, dtype=torch.float32)
            output.append(motion_model._encode(projections))
        motion_model.coefficients = torch.cat(output)
        for phase in case.phase_labels:
            phase_rows = np.flatnonzero(np.asarray(case.state_labels) == phase)
            if phase_rows.size:
                rows = torch.as_tensor(phase_rows, device=device)
                motion_model.phase_coefficients[phase] = motion_model.coefficients[rows].mean(dim=0)
    return motion_model

