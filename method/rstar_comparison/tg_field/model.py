"""TG-Field geometry-aware radiative Gaussian reconstruction."""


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


from ..shared.gaussian_ops import (
    Detector,
    VoxelGrid,
    _adapt_cloud,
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


def _isotropic_tv(volume):
    if min(volume.shape) < 2:
        return _tv(volume)
    base = volume[:-1, :-1, :-1]
    terms = (volume[1:, :-1, :-1] - base, volume[:-1, 1:, :-1] - base, volume[:-1, :-1, 1:] - base)
    return (sum(value.square() for value in terms) + 1e-12).sqrt().mean()


def _iterations_initial(case, grid, cameras, stride, cgls_steps, asd_steps, device):
    if stride == 1 and torch.device(device).type == "cuda" and "DSO" in case.geometry:
        from tigre.algorithms import cgls
        from tigre.algorithms.pocs_algorithms import ASD_POCS

        from ..acquisition import _gpu_ids, _sized_geometry, tigre_geometry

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
