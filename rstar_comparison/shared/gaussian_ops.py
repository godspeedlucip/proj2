"""Radiative Gaussian models, finite-ray projection and voxelization."""


from __future__ import annotations
import math
from dataclasses import dataclass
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


def _fit_grid(case, requested):
    if requested is None:
        return VoxelGrid.from_case(case)
    dims = tuple(min(int(requested), n) for n in case.output_shape_zyx)
    return VoxelGrid.from_case(case, dims)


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
