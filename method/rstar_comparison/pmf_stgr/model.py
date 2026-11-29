"""PMF-STGR projection-conditioned Gaussian motion reconstruction."""


from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Optional
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


from ..shared.gaussian_ops import (
    Detector,
    RadiativeGaussians,
    VoxelGrid,
    _adapt_cloud,
    _detector_shape,
    _fit_grid,
    _initial_cloud,
    _parameter_groups,
    _rasterize,
    _signal_range,
    _ssim_loss,
    _training_data,
    _tv,
    _voxel_project,
)


def _warp(reference, displacement, grid, sample_grid=None):
    low, extent, _ = grid.scales(reference)
    points = (grid if sample_grid is None else sample_grid).points(reference)
    xyz = ((points + displacement.movedim(0, -1) - low) / extent) * 2 - 1
    return F.grid_sample(reference[None, None], xyz[None], padding_mode="zeros", align_corners=False)[0, 0]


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
