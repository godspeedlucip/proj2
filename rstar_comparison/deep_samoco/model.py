"""Deep SAMoCo from Maier et al., Medical Physics 52 e17911, 2025.

Single-view normalized updates (Eq. 7) feed the motion U-Net. Its target-to-source
fields warp individually filtered backprojections (Eq. 5). A separately trained
U-Net estimates the residual correction (Eq. 14).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..acquisition import _gpu_ids, tigre_geometry


@dataclass(frozen=True)
class SAMoCoConfig:
    levels: int = 6
    base_width: int = 8
    lr: float = 1e-4
    dvf_epochs: int = 500
    dvf_draws: int = 1_000
    dvf_batch: int = 4
    rac_epochs: int = 300
    rac_sequences: int = 50
    rac_views: int = 657
    validation_draws: int = 8
    seed: int = 2026
    intensity_scale: float = 0.02

    @classmethod
    def smoke(cls):
        return cls(levels=3, base_width=4, dvf_epochs=1, dvf_draws=2, dvf_batch=1,
                   rac_epochs=1, rac_sequences=1, rac_views=4, validation_draws=1)


def motion_warp(volume, displacement_mm, spacing_zyx):
    """Warp source [B,C,Z,Y,X] to the field's target lattice."""
    if volume.ndim != 5 or displacement_mm.shape != (volume.shape[0], 3, *volume.shape[-3:]):
        raise ValueError("DVF must be [B,3,Z,Y,X] with the source spatial shape")
    shape = volume.shape[-3:]
    axes = [2 * (torch.arange(n, device=volume.device, dtype=volume.dtype) + .5) / n - 1 for n in shape]
    identity = torch.stack(torch.meshgrid(*axes, indexing="ij")[::-1], -1)
    scale = volume.new_tensor([2 / (n * s) for n, s in zip(shape, spacing_zyx)])
    displacement = displacement_mm * scale[None, :, None, None, None]
    grid = identity + displacement.flip(1).movedim(1, -1)
    return F.grid_sample(volume, grid, padding_mode="zeros", align_corners=False)


def _double_conv(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv3d(in_channels, out_channels, 3, padding=1), nn.PReLU(out_channels),
        nn.Conv3d(out_channels, out_channels, 3, padding=1), nn.PReLU(out_channels),
    )


class _VolumeUNet(nn.Module):
    def __init__(self, inputs, outputs, levels, base):
        super().__init__()
        width = [base * 2 ** step for step in range(levels)]
        self.alignment = 2 ** (levels - 1)
        self.encoder = nn.ModuleList(_double_conv(a, b) for a, b in zip((inputs, *width), width))
        self.decoder = nn.ModuleList(
            _double_conv(in_ch + skip_ch, skip_ch)
            for in_ch, skip_ch in zip(reversed(width[1:]), reversed(width[:-1]))
        )
        self.output = nn.Conv3d(width[0], outputs, 3, padding=1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, image):
        shape = image.shape[-3:]
        padding = tuple(p for n in reversed(shape) for p in (0, -n % self.alignment))
        features = F.pad(image, padding, mode="replicate")
        skips = []
        for layer in self.encoder[:-1]:
            features = layer(features)
            skips.append(features)
            features = F.max_pool3d(features, 2)
        features = self.encoder[-1](features)
        for skip, layer in zip(reversed(skips), self.decoder):
            features = F.interpolate(features, scale_factor=2, mode="nearest")
            features = layer(torch.cat((features, skip), 1))
        return self.output(features)[..., :shape[0], :shape[1], :shape[2]]


class SAMoCoPhysics:
    """Single-angle reconstruction and normalized simultaneous iterative update."""
    def __init__(self, case, device, supervision=None):
        self.case, self.device = case, torch.device(device)
        self.geometry = tigre_geometry(case.geometry)
        self.shape = case.output_shape_zyx
        self.filter = case.geometry.get("filter", "ram_lak")
        self.gpus = _gpu_ids(self.device)
        reference = case.initial_fdk() if supervision is None else self._simulate_reference(supervision)
        self.reference = torch.as_tensor(reference, device=self.device)
        self.ones = torch.ones_like(self.reference)
        cache_bytes = 2 * self.reference.numel() * self.reference.element_size() * len(case)
        self.cache = {} if cache_bytes <= 128 * 2**20 else None

    def _simulate_reference(self, supervision):
        """Blur the same training anatomy by FDK of a mixed simulated scan."""
        import tigre.algorithms

        case = self.case
        phases = np.asarray([case.phase_labels.index(label) for label in case.state_labels])
        training_phase = np.rint(phases * (supervision.phases - 1) / (len(case.phase_labels) - 1)).astype(int)
        data = np.empty((len(case), *case.geometry["nDetector"]), dtype=np.float32)
        for phase in np.unique(training_phase):
            rows = np.flatnonzero(training_phase == phase)
            volume = supervision.volume(int(phase), self.device)
            for block in np.array_split(rows, (len(rows) + 31) // 32):
                data[block] = case.project(volume, block).detach().cpu().numpy()
        result = tigre.algorithms.fdk(data, self.geometry, case.angles_rad,
                                      filter=self.filter, gpuids=self.gpus)
        if not np.isfinite(result).all():
            raise FloatingPointError("Simulated training scan FDK returned nonfinite values")
        return result

    def _angle(self, row):
        return self.case.angles_rad[row:row + 1]

    def project_phase(self, volume, row):
        return self.case.project(volume, [row]).detach()

    def modified(self, frame, row):
        import tigre

        reference = self.project_phase(self.reference, row)
        length = self.project_phase(self.ones, row)
        projection_residual = torch.where(length > 1e-7, (frame - reference) / length.clamp_min(1e-7), 0)

        def adjoint(value):
            return tigre.Atb(np.ascontiguousarray(value.detach().cpu().numpy(), dtype=np.float32),
                             self.geometry, self._angle(row), backprojection_type="matched", gpuids=self.gpus)

        numerator = torch.as_tensor(adjoint(projection_residual), device=self.device)
        coverage = torch.as_tensor(adjoint(torch.ones_like(frame)), device=self.device)
        return self.reference + torch.where(coverage > 1e-7, numerator / coverage.clamp_min(1e-7), 0)

    def sar(self, frame, row, scan_length):
        import tigre.algorithms

        raw = tigre.algorithms.fdk(
            np.ascontiguousarray(frame.detach().cpu().numpy(), dtype=np.float32),
            self.geometry, self._angle(row), filter=self.filter, gpuids=self.gpus,
        )
        # TIGRE divides by its angle count. Each SAR contributes 1/N of the full-scan scale.
        result = torch.as_tensor(raw, device=self.device) / scan_length
        if not torch.isfinite(result).all():
            raise FloatingPointError("Single-angle filtered backprojection is nonfinite")
        return result

    def view(self, row):
        if self.cache is not None and row in self.cache:
            return self.cache[row]
        frame = torch.as_tensor(self.case.read_views([row]), device=self.device)
        result = self.modified(frame, row), self.sar(frame, row, len(self.case))
        if self.cache is not None:
            self.cache[row] = result
        return result

    def iter_views(self, rows):
        for row in rows:
            row = int(row)
            yield row, *self.view(row)


class DeepSAMoCo(nn.Module):
    def __init__(self, config=SAMoCoConfig()):
        super().__init__()
        self.config = config
        self.motion = _VolumeUNet(2, 3, config.levels, config.base_width)
        self.rac = _VolumeUNet(1, 1, config.levels, config.base_width)
        self.history = []

    def estimate_dvf(self, source_g, target_g):
        """DVF n→i in millimetres, components ordered Z,Y,X."""
        return self.motion(torch.cat((source_g, target_g), dim=1) / self.config.intensity_scale)

    def correct(self, estimate):
        return estimate + self.config.intensity_scale * self.rac(estimate / self.config.intensity_scale)

    @torch.inference_mode()
    def reconstruct(self, physics, reference_index, source_indices, spacing_zyx, use_rac=True):
        target, _ = physics.view(reference_index)
        target = target[None, None]
        combined = torch.zeros_like(target)
        for row, modified, sar in physics.iter_views(source_indices):
            wrapped = sar[None, None]
            if row != reference_index:
                field = self.estimate_dvf(modified[None, None], target)
                wrapped = motion_warp(wrapped, field, spacing_zyx)
            combined += wrapped
        return (self.correct(combined) if use_rac else combined)[0, 0]

    def render_view(self, case, reference_index, physics=None, *, use_rac=True):
        self.eval()
        if reference_index not in range(len(case)):
            raise ValueError("Unknown reference view")
        if physics is None:
            physics = SAMoCoPhysics(case, next(self.parameters()).device)
        return self.reconstruct(
            physics, reference_index, range(len(case)), case.geometry["voxel_spacing_zyx_mm"], use_rac,
        )

    def render_phase(self, case, phase_label, physics=None):
        rows = np.flatnonzero(case.state_labels == phase_label)
        if not rows.size:
            raise ValueError(f"Phase {phase_label} has no view in this scan")
        middle = (len(case) - 1) / 2
        return self.render_view(case, int(rows[np.argmin(np.abs(rows - middle))]), physics)


class SAMoCoSupervision:
    """Independent training or validation volumes with dense target-to-source DVFs."""

    def __init__(self, case, path):
        self.case, self.path = case, Path(path).resolve()
        with h5py.File(self.path, "r") as f:
            owner = f.attrs.get("animal_id")
            if owner != str(case.row["animal_id"]):
                raise ValueError("Motion training data does not belong to the acquisition animal")
            volumes = f["volumes_mu"]
            count = len(volumes)
            if count < 2 or volumes.shape != (count, *case.output_shape_zyx):
                raise ValueError("Training volumes must use the physical fitting grid [T,Z,Y,X]")
            expected = (count, count, 3, *case.output_shape_zyx)
            if f["dvf_mm_zyx"].shape != expected:
                raise ValueError("Training DVFs must have shape [target,source,3,Z,Y,X]")
            spacing = f.attrs.get("spacing_zyx_mm")
            center = f.attrs.get("center_zyx_mm")
            if (spacing is None or center is None or not np.allclose(spacing, case.geometry["voxel_spacing_zyx_mm"])
                    or not np.allclose(center, case.geometry["center_zyx_mm"])):
                raise ValueError("Motion supervision and fitting scanner lattice differ")
        self.phases = count

    def volume(self, phase, device):
        with h5py.File(self.path, "r") as f:
            value = np.asarray(f["volumes_mu"][phase], dtype=np.float32)
        if not np.isfinite(value).all() or np.min(value) < 0:
            raise ValueError("Training CT must contain finite, nonnegative attenuation")
        return torch.as_tensor(value, device=device)

    def field(self, target, source, device):
        with h5py.File(self.path, "r") as f:
            value = np.asarray(f["dvf_mm_zyx"][target, source], dtype=np.float32)
        if not np.isfinite(value).all():
            raise ValueError("Training DVF contains nonfinite values")
        return torch.as_tensor(value, device=device)


def prepare_registered_motion(planning_volumes, out, spacing_zyx, center_zyx, animal_id, iterations=50):
    """Produce train-only directional DVFs with diffeomorphic Demons as the DIR backend.

    Volumes must be pre-aligned to a common scanner grid. The original study used
    VoxelMorph and permits alternative deformable registration.
    """
    import SimpleITK as sitk

    data = np.asarray(planning_volumes, dtype=np.float32)
    if data.ndim != 4 or len(data) < 2 or not np.isfinite(data).all() or np.any(data < 0):
        raise ValueError("Expected [T,Z,Y,X] finite, nonnegative complete training CT")
    spacing = np.asarray(spacing_zyx, dtype=float)
    center = np.asarray(center_zyx, dtype=float)
    if spacing.shape != (3,) or center.shape != (3,) or np.any(spacing <= 0):
        raise ValueError("Invalid training scanner geometry")
    origin = center - (np.asarray(data.shape[1:]) - 1) * spacing / 2
    images = []
    for volume in data:
        # Registration works in an intensity range comparable to HU.
        image = sitk.GetImageFromArray(volume * 50_000)
        image.SetSpacing(spacing[::-1].tolist())
        image.SetOrigin(origin[::-1].tolist())
        images.append(image)
    shape = (len(data), len(data), 3, *data.shape[1:])
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    with h5py.File(out, "x") as f:
        f.attrs["animal_id"], f.attrs["registration"] = str(animal_id), "diffeomorphic_demons"
        f.attrs["spacing_zyx_mm"], f.attrs["center_zyx_mm"] = spacing, center
        f.create_dataset("volumes_mu", data=data, compression="gzip")
        fields = f.create_dataset("dvf_mm_zyx", shape=shape, dtype=np.float32, compression="gzip")
        for target, fixed in enumerate(images):
            for source, moving in enumerate(images):
                if source == target:
                    continue
                registration = sitk.DiffeomorphicDemonsRegistrationFilter()
                registration.SetNumberOfIterations(iterations)
                registration.SetStandardDeviations(1.5)
                field = sitk.GetArrayFromImage(registration.Execute(fixed, moving))
                fields[target, source] = np.moveaxis(field[..., ::-1], -1, 0)


def _motion_example(supervision, physics, rng):
    first, second = map(int, rng.integers(supervision.phases, size=2))
    first_view, second_view = map(int, rng.integers(len(physics.case), size=2))
    source = supervision.volume(first, physics.device)
    target = supervision.volume(second, physics.device)
    source_g = physics.modified(physics.project_phase(source, first_view), first_view)
    target_g = physics.modified(physics.project_phase(target, second_view), second_view)
    field = supervision.field(second, first, physics.device)
    return source_g[None, None], target_g[None, None], field[None]


def _rac_example(supervision, physics, rng, requested_views):
    case = physics.case
    if requested_views < 2:
        raise ValueError("RAC training requires multiple angles")
    ranges = np.arange(len(case), dtype=np.int64)
    # Use measured gantry sampling for this acquisition. Preserve the angular
    # endpoints if the experiment requests fewer views.
    rows = ranges[np.rint(np.linspace(0, len(case) - 1, min(requested_views, len(case)))).astype(int)]
    labels = rng.integers(supervision.phases, size=len(rows))
    reference = int(labels[len(rows) // 2])
    ref_volume = supervision.volume(reference, physics.device)
    estimate = torch.zeros_like(ref_volume)
    ideal = torch.zeros_like(ref_volume)
    spacing = case.geometry["voxel_spacing_zyx_mm"]
    for row, source in zip(rows, labels):
        row, source = int(row), int(source)
        single = physics.project_phase(supervision.volume(source, physics.device), row)
        field = supervision.field(reference, source, physics.device)
        sar = physics.sar(single, row, len(rows))
        estimate += motion_warp(sar[None, None], field[None], spacing)[0, 0]
        ideal += physics.sar(physics.project_phase(ref_volume, row), row, len(rows))
    return estimate[None, None], ideal[None, None]


def fit_deep_samoco(train_cases, val_cases, config=SAMoCoConfig(), device="cuda"):
    """Fit motion then RAC using independent animal sets of SAMoCoSupervision objects."""
    import copy

    train_cases, val_cases = list(train_cases), list(val_cases)
    identities = [{str(x.case.row["animal_id"]) for x in cases} for cases in (train_cases, val_cases)]
    if not all(identities) or identities[0] & identities[1]:
        raise ValueError("Training and validation must be nonempty and animal-disjoint")
    torch.manual_seed(config.seed)
    model = DeepSAMoCo(config).to(device)
    train_physics = [SAMoCoPhysics(item.case, device, item) for item in train_cases]
    val_physics = [SAMoCoPhysics(item.case, device, item) for item in val_cases]
    for task, network, epochs, draws in (("motion", model.motion, config.dvf_epochs, config.dvf_draws),
                                        ("rac", model.rac, config.rac_epochs, config.rac_sequences)):
        batch = config.dvf_batch if task == "motion" else 1
        optimizer = torch.optim.Adam(network.parameters(), lr=config.lr)
        best_loss, best = float("inf"), None
        if min(epochs, draws, batch, config.validation_draws) < 1:
            raise ValueError("Training and validation counts must be positive")

        def loss_fn(supervision, projector, rng):
            if task == "motion":
                source, reference, target = _motion_example(supervision, projector, rng)
                return F.mse_loss(model.estimate_dvf(source, reference), target)
            estimate, target = _rac_example(supervision, projector, rng, config.rac_views)
            return F.mse_loss(model.correct(estimate), target)

        for epoch in range(epochs):
            model.train()
            order_rng = np.random.default_rng(config.seed + 10 * epoch)
            batches = [(case_id, draw) for case_id in range(len(train_cases)) for draw in range(draws)]
            order_rng.shuffle(batches)
            train_loss = 0.0
            for start in range(0, len(batches), batch):
                optimizer.zero_grad(set_to_none=True)
                group = batches[start:start + batch]
                for case_id, draw in group:
                    # Keep RAC's simulated training sequences fixed across its epochs.
                    seed = config.seed + case_id * draws + draw + (epoch * len(batches) if task == "motion" else 0)
                    loss = loss_fn(train_cases[case_id], train_physics[case_id], np.random.default_rng(seed))
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Nonfinite SAMoCo {task} training loss")
                    (loss / len(group)).backward()
                    train_loss += float(loss.detach())
                optimizer.step()
            model.eval()
            errors = []
            with torch.inference_mode():
                for case_id, (supervision, projector) in enumerate(zip(val_cases, val_physics)):
                    rng = np.random.default_rng(config.seed + 8_192 + case_id)
                    errors.extend(float(loss_fn(supervision, projector, rng)) for _ in range(config.validation_draws))
            validation = float(np.mean(errors))
            if validation < best_loss:
                best_loss = validation
                best = copy.deepcopy({key: value.detach().cpu() for key, value in network.state_dict().items()})
            model.history.append(dict(task=task, epoch=epoch + 1, train_mse=train_loss / len(batches),
                                      validation_mse=validation))
        if best is None:
            raise FloatingPointError(f"No finite {task} validation result")
        network.load_state_dict(best)
    return model.eval()

