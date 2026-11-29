"""4D-Precise planning-prior reconstruction, Zakeri et al., CMPB 250 (2024).
https://doi.org/10.1016/j.cmpb.2024.108158
"""

from dataclasses import dataclass, replace
from pathlib import Path
import subprocess
import tempfile
from typing import Optional

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ..acquisition import project_volume


def _bone_mask(hu):
    from scipy.ndimage import binary_closing, binary_opening

    threshold = (hu >= 200) & (hu <= 3000)
    processed = binary_opening(binary_closing(threshold))
    # Tiny grids can contain legitimate objects below the morphology's support.
    return processed if processed.any() else threshold


@dataclass(frozen=True)
class PrecisePrior:
    """An independent planning scan on the treatment fitting grid.

    Reference is [Z,Y,X] in mm^-1. Gaussian means are [P,Z,Y,X,3] with
    scanner-mm XYZ components. For every point on the phase grid the field
    maps the point back into the reference CT for trilinear sampling.
    """

    reference_mu_zyx: np.ndarray
    mean_dvf_mm_xyz: np.ndarray
    phase_labels: tuple
    source_id: str
    voxel_spacing_zyx_mm: tuple
    center_zyx_mm: tuple
    bone_mask_zyx: Optional[np.ndarray] = None

    def __post_init__(self):
        reference = np.asarray(self.reference_mu_zyx, dtype=np.float32)
        means = np.asarray(self.mean_dvf_mm_xyz, dtype=np.float32)
        labels = tuple(self.phase_labels)
        spacing = tuple(self.voxel_spacing_zyx_mm)
        center = tuple(self.center_zyx_mm)
        if reference.ndim != 3 or min(reference.shape) < 1:
            raise ValueError("planning reference must have a nonempty ZYX shape")
        if not np.isfinite(reference).all() or (reference < 0).any():
            raise ValueError("planning reference must contain finite nonnegative attenuation")
        if means.shape != (len(labels), *reference.shape, 3) or not np.isfinite(means).all():
            raise ValueError("planning mean DVFs require a finite [phase,Z,Y,X,3] array")
        if len(labels) < 2 or len(labels) != len(set(labels)):
            raise ValueError("planning phase labels must be unique and ordered")
        if not isinstance(self.source_id, str) or not self.source_id.strip():
            raise ValueError("the independent planning scan requires a source ID")
        if len(spacing) != 3 or len(center) != 3 or min(spacing) <= 0 or not np.isfinite(spacing + center).all():
            raise ValueError("planning grid needs finite ZYX center and positive voxel spacing")
        bone = self.bone_mask_zyx
        if bone is None:
            # External attenuation priors use the documented water coefficient.
            bone = _bone_mask(1000 * (reference / 0.02 - 1))
        elif tuple(np.shape(bone)) != reference.shape:
            raise ValueError("planning bone mask must be on the reference grid")
        object.__setattr__(self, "reference_mu_zyx", reference)
        object.__setattr__(self, "mean_dvf_mm_xyz", means)
        object.__setattr__(self, "phase_labels", labels)
        object.__setattr__(self, "voxel_spacing_zyx_mm", spacing)
        object.__setattr__(self, "center_zyx_mm", center)
        object.__setattr__(self, "bone_mask_zyx", np.asarray(bone, dtype=np.bool_))

    @classmethod
    def from_npz(cls, path):
        with np.load(path, allow_pickle=False) as file:
            return cls(
                file["reference_mu_zyx"], file["mean_dvf_mm_xyz"],
                tuple(file["phase_labels"].tolist()), str(file["source_id"].item()),
                tuple(file["voxel_spacing_zyx_mm"].tolist()),
                tuple(file["center_zyx_mm"].tolist()),
                file["bone_mask_zyx"] if "bone_mask_zyx" in file else None,
            )

    @classmethod
    def from_planning_cts(
        cls, reference_hu_zyx, planning_hu_pzyx, phase_labels, source_id, geometry,
        *, mu_water=0.02, reg_f3d="reg_f3d", reg_transform="reg_transform",
    ):
        """Register pre-aligned independent planning CTs using Appendix A settings."""
        import nibabel as nib

        reference = np.asarray(reference_hu_zyx, dtype=np.float32)
        planning = np.asarray(planning_hu_pzyx, dtype=np.float32)
        labels = tuple(phase_labels)
        shape = tuple(geometry["shape_zyx"])
        if reference.shape != shape or planning.shape != (len(labels), *shape):
            raise ValueError("independent planning CTs must already match the treatment fitting grid")
        if not np.isfinite(reference).all() or not np.isfinite(planning).all() or mu_water <= 0:
            raise ValueError("planning scans and water attenuation must be finite")
        spacing, center = geometry["voxel_spacing_zyx_mm"], geometry["center_zyx_mm"]
        affine = _nifti_affine(geometry)
        fields = []
        with tempfile.TemporaryDirectory(prefix="precise4d-niftyreg-") as directory:
            root = Path(directory)
            ref_path, phase_path = root / "reference.nii.gz", root / "phase.nii.gz"
            cpp_path, res_path, disp_path = root / "control.nii.gz", root / "warped.nii.gz", root / "displacement.nii.gz"
            nib.save(nib.Nifti1Image(reference.transpose(2, 1, 0), affine), ref_path)
            for phase in planning:
                nib.save(nib.Nifti1Image(phase.transpose(2, 1, 0), affine), phase_path)
                # NiftyReg samples floating reference anatomy on the fixed phase grid.
                subprocess.run(
                    [str(reg_f3d), "-ref", str(phase_path), "-flo", str(ref_path),
                     "--lncc", "3", "-sx", "5", "-sy", "5", "-sz", "5",
                     "-maxit", "300", "-be", "0.015", "-cpp", str(cpp_path),
                     "-res", str(res_path)], check=True, cwd=root,
                )
                subprocess.run(
                    [str(reg_transform), "-ref", str(phase_path), "-disp", str(cpp_path),
                     str(disp_path)], check=True, cwd=root,
                )
                image = nib.load(disp_path)
                fields.append(_niftyreg_dvf(image, shape, affine))
        reference_mu = np.maximum(1 + reference / 1000, 0) * mu_water
        return cls(reference_mu, np.stack(fields), labels, source_id, spacing, center, _bone_mask(reference))

    def validate_case(self, case):
        if (tuple(case.output_shape_zyx) != self.reference_mu_zyx.shape
                or not np.allclose(case.geometry["voxel_spacing_zyx_mm"], self.voxel_spacing_zyx_mm)
                or not np.allclose(case.geometry["center_zyx_mm"], self.center_zyx_mm)):
            raise ValueError("independent planning prior must be registered to the treatment fitting grid")
        if tuple(case.phase_labels) != self.phase_labels:
            raise ValueError("planning and treatment phase labels must have the same order")
        if self.source_id == getattr(case, "row", {}).get("case_id"):
            raise ValueError("planning source ID must identify an independent acquisition")


def _nifti_affine(geometry):
    xyz_spacing = np.asarray(geometry["voxel_spacing_zyx_mm"])[::-1]
    xyz_center = np.asarray(geometry["center_zyx_mm"])[::-1]
    xyz_shape = np.asarray(geometry["shape_zyx"])[::-1]
    affine = np.diag([*xyz_spacing, 1.0])
    affine[:3, 3] = xyz_center - (xyz_shape - 1) * xyz_spacing / 2
    return affine


def _niftyreg_dvf(image, shape, affine):
    dense = np.asarray(image.dataobj, dtype=np.float32)
    if dense.ndim == 5 and dense.shape[3] == 1:
        dense = dense[:, :, :, 0, :]
    if dense.shape != (*shape[::-1], 3) or not np.allclose(image.affine, affine):
        raise ValueError("NiftyReg displacement must be on the fixed phase grid")
    return dense.transpose(2, 1, 0, 3)


@dataclass(frozen=True)
class Precise4DConfig:
    detector_size: int = 128
    planes: int = 32
    unet_levels: int = 7
    sequence_length: int = 7
    projection_gap: int = 2
    learning_rate: float = 1e-3
    bone_weight: float = 0.7
    smooth_weight: float = 0.3
    monte_carlo_samples: int = 1
    epochs: int = 1
    steps_per_epoch: Optional[int] = None
    phase_source: str = "amsterdam"
    phase_offset_cycles: float = 0.0
    shroud_unsharp_window: int = 650
    shroud_maximum_shift: int = 12
    roi_trim_fraction: float = 0.1
    checkpoint_drr: bool = True
    seed: int = 0

    def __post_init__(self):
        if min(self.detector_size, self.planes, self.unet_levels, self.sequence_length,
               self.projection_gap, self.monte_carlo_samples, self.epochs,
               self.shroud_unsharp_window, self.shroud_maximum_shift) < 1:
            raise ValueError("4D-Precise sizes, gap, epochs and sample counts must be positive")
        scale = 2 ** (self.unet_levels - 1)
        if self.detector_size < max(2, scale) or self.detector_size % scale:
            raise ValueError("detector size must be divisible by the U-Net scale")
        if self.phase_source not in ("amsterdam", "simulation_labels"):
            raise ValueError("phase_source must be amsterdam or simulation_labels")
        if not 0 <= self.roi_trim_fraction < 0.5 or not np.isfinite(self.phase_offset_cycles):
            raise ValueError("invalid phase offset or halo trim fraction")
        if self.learning_rate <= 0 or min(self.bone_weight, self.smooth_weight) < 0:
            raise ValueError("invalid learning rate or loss weight")
        if self.steps_per_epoch is not None and self.steps_per_epoch < 1:
            raise ValueError("steps_per_epoch must be positive")

    @classmethod
    def smoke(cls, **overrides):
        config = cls(
            detector_size=8, planes=4, unet_levels=2, sequence_length=2,
            projection_gap=1, steps_per_epoch=2, phase_source="simulation_labels",
            checkpoint_drr=False,
        )
        return replace(config, **overrides)


def _contrast_image(line_integrals, clahe):
    transmission = np.exp(-np.maximum(line_integrals, 0))
    raster = np.rint(255 * transmission).astype(np.uint8)
    return clahe.apply(raster).astype(np.float32) / 255


def sequence_windows(count, length, gap):
    starts = count - (length - 1) * gap
    if starts < 1:
        raise ValueError("too few projections for the requested chronological window")
    return np.arange(starts)[:, None] + gap * np.arange(length)[None, :]


def amsterdam_shroud_phases(
    projections, bins=10, *, phase_offset_cycles=0.0, unsharp_window=650, maximum_shift=12,
):
    """Extract the CLAHE/shroud trace and Hilbert bins from chronological line integrals.

    SciPy implements the RTK-style derivative, unsharp shroud and sequential 1D
    translations. Offsets align the recovered phase origin with the planning bins.
    """
    import cv2
    from scipy.ndimage import gaussian_filter1d, uniform_filter1d
    from scipy.optimize import minimize_scalar
    from scipy.signal import detrend, hilbert

    clahe = cv2.createCLAHE(clipLimit=5, tileGridSize=(3, 3))
    profiles = []
    for projection in projections:
        enhanced = _contrast_image(projection, clahe)
        derivative = gaussian_filter1d(enhanced, sigma=4, order=1, axis=0, mode="nearest")
        profiles.append(np.maximum(derivative, 0).sum(axis=1))
    shroud = np.asarray(profiles, dtype=np.float64)
    if shroud.ndim != 2 or min(shroud.shape) < 4 or bins < 2:
        raise ValueError("respiratory phase extraction needs a chronological series and detector rows")
    width = min(unsharp_window, len(shroud))
    width -= (width + 1) % 2
    shroud = shroud - uniform_filter1d(shroud, width, axis=0, mode="nearest")
    if np.max(np.ptp(shroud, axis=0)) < 1e-6:
        raise ValueError("no respiratory shroud variation found in the projections")
    shifts = [0.0]
    pixels = np.arange(shroud.shape[1], dtype=np.float64)
    margin = min(maximum_shift, len(pixels) // 4)
    interior = pixels[margin:-margin]
    for fixed, moving in zip(shroud[:-1], shroud[1:]):
        fixed_interior = fixed[margin:-margin]

        def cost(shift):
            residual = fixed_interior - np.interp(interior + shift, pixels, moving)
            return np.mean(residual ** 2)

        integer = min(range(-margin, margin + 1), key=cost)
        low, high = max(-margin, integer - 1), min(margin, integer + 1)
        translation = minimize_scalar(cost, bounds=(low, high), method="bounded").x
        shifts.append(translation)
    breathing = detrend(np.cumsum(shifts))
    if breathing.std() < 1e-4:
        raise ValueError("no respiratory motion found in the shroud")
    phase = (np.angle(hilbert(breathing)) / (2 * np.pi) + phase_offset_cycles) % 1.0
    return breathing.astype(np.float32), np.floor(phase * bins).astype(np.int64)


def _grid(reference):
    axes = [2 * (torch.arange(n, device=reference.device, dtype=reference.dtype) + 0.5) / n - 1
            for n in reference.shape]
    return torch.stack(torch.meshgrid(*axes, indexing="ij")[::-1], dim=-1)


def warp_reference(reference, dvf_mm_xyz, spacing_zyx_mm, grid=None):
    """Spatial transformer with physical scanner XYZ DVFs and attenuation output."""
    if grid is None:
        grid = _grid(reference)
    mm_per_half_grid = reference.new_tensor(
        [n * spacing / 2 for n, spacing in zip(reference.shape[::-1], spacing_zyx_mm[::-1])]
    )
    unbatched = dvf_mm_xyz.ndim == 4
    fields = dvf_mm_xyz.unsqueeze(0) if unbatched else dvf_mm_xyz
    warped = F.grid_sample(
        reference[None, None].expand(len(fields), -1, -1, -1, -1),
        grid + fields / mm_per_half_grid, mode="bilinear", padding_mode="zeros", align_corners=False,
    )[:, 0]
    return warped[0] if unbatched else warped


def displacement_kl(mean, log_variance, prior_mean):
    """Mean voxel/component KL for a diagonal Gaussian relative to unit covariance."""
    return 0.5 * (torch.expm1(log_variance) - log_variance + (mean - prior_mean).square()).mean()


def _smoothness(dvf, spacing):
    terms = [
        (torch.diff(dvf, dim=axis) / delta).square().mean()
        for axis, delta in zip(range(3), spacing) if dvf.shape[axis] > 1
    ]
    return sum(terms, dvf.new_zeros(()))


def _gradient_magnitude(images):
    dv, du = torch.gradient(images, dim=(-2, -1))
    return torch.sqrt(du.square() + dv.square() + 1e-12)


def _masked_gradient_ssim(estimated, observed, mask):
    a, b = _gradient_magnitude(estimated)[mask], _gradient_magnitude(observed)[mask]
    ma, mb = a.mean(), b.mean()
    da, db = a - ma, b - mb
    lum = (2 * ma * mb + 0.01 ** 2) / (ma.square() + mb.square() + 0.01 ** 2)
    cs = (2 * (da * db).mean() + 0.03 ** 2) / (da.square().mean() + db.square().mean() + 0.03 ** 2)
    return (lum * cs).clamp(-1, 1)


def _bone_roi(bone_line_integrals, trim_fraction):
    import cv2

    bone = bone_line_integrals.detach().cpu().numpy()
    height, width = bone.shape
    trim = int(height * trim_fraction)
    interior = bone[trim:height - trim]
    region = np.zeros_like(bone, dtype=np.uint8)
    if interior.max() > 0 and np.ptp(interior) > 0:
        raster = cv2.normalize(interior, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        _, threshold = cv2.threshold(raster, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        size = min(13, *interior.shape)
        closed = cv2.morphologyEx(threshold, cv2.MORPH_CLOSE, np.ones((size, size), dtype=np.uint8))
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = np.zeros_like(raster)
        if contours:
            cv2.drawContours(filled, [max(contours, key=cv2.contourArea)], -1, 1, cv2.FILLED)
        region[trim:height - trim] = filled
    if not region.any():
        region[trim:height - trim] = 1
    return torch.as_tensor(region, dtype=torch.bool, device=bone_line_integrals.device)


def _conv(in_channels, out_channels):
    return nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, padding=1), nn.LeakyReLU(0.2))


@dataclass
class PreciseSequence:
    mean_mm_xyz: torch.Tensor
    std_mm_xyz: torch.Tensor
    volumes: torch.Tensor


class Precise4D(nn.Module):
    """Time-distributed projection U-Net with recurrent latent Gaussian posterior."""

    def __init__(self, prior, config=Precise4DConfig()):
        super().__init__()
        self.config = config
        self.prior = prior
        reference = torch.as_tensor(prior.reference_mu_zyx)
        self.register_buffer("reference", reference, persistent=False)
        self.register_buffer("planning_means", torch.as_tensor(prior.mean_dvf_mm_xyz), persistent=False)
        self.register_buffer("bone_mask", torch.as_tensor(prior.bone_mask_zyx), persistent=False)
        self.register_buffer("grid", _grid(reference), persistent=False)
        self.history = []
        self._phase_case = None
        self._phase_indices = None
        width = config.planes
        self.encoders = nn.ModuleList([_conv(1, width)] + [_conv(width, width) for _ in range(config.unet_levels - 1)])
        latent_side = config.detector_size // (2 ** (config.unet_levels - 1))
        latent_features = width * latent_side ** 2
        self.recurrent = nn.LSTM(latent_features, latent_features, batch_first=True)
        self.upsample = nn.ModuleList(
            [nn.ConvTranspose2d(width, width, 4, stride=2, padding=1) for _ in range(config.unet_levels - 1)]
        )
        self.decoders = nn.ModuleList([_conv(2 * width, width) for _ in range(config.unet_levels - 1)])
        self.mean_head = nn.Conv2d(width, 3 * reference.shape[0], 1)
        self.variance_head = nn.Conv2d(width, 3 * reference.shape[0], 1)
        for layer in (self.mean_head, self.variance_head):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, projections):
        """Return [T,Z,Y,X,3] mean and log variance from chronological kV images."""
        value = projections
        skips = []
        for index, encoder in enumerate(self.encoders):
            value = encoder(value)
            if index + 1 < len(self.encoders):
                skips.append(value)
                value = F.max_pool2d(value, 2)
        recurrent, _ = self.recurrent(value.flatten(1).unsqueeze(0))
        value = recurrent.reshape_as(value)
        for up, decode, skip in zip(self.upsample, self.decoders, reversed(skips)):
            value = decode(torch.cat((up(value), skip), dim=1))
        z, y, x = self.reference.shape
        if value.shape[-2:] != (y, x):
            value = F.interpolate(value, size=(y, x), mode="bilinear", align_corners=False)

        def field(head):
            return head(value).reshape(len(value), z, 3, y, x).permute(0, 1, 3, 4, 2)

        return field(self.mean_head), field(self.variance_head).clamp(-12.0, 6.0)

    def warp(self, dvf_mm_xyz):
        return warp_reference(self.reference, dvf_mm_xyz, self.prior.voxel_spacing_zyx_mm, self.grid)

    def _phases(self, case):
        if self._phase_case is not case:
            self.prior.validate_case(case)
            self._phase_indices = _phase_indices(case, self.config)
            self._phase_case = case
        return self._phase_indices

    @torch.no_grad()
    def predict_sequence(self, case, row_indices):
        """Predict posterior mean, standard deviation, and MAP 3D volumes per view."""
        self.prior.validate_case(case)
        rows = np.asarray(row_indices)
        if (rows.ndim != 1 or not 1 <= len(rows) <= self.config.sequence_length
                or not np.issubdtype(rows.dtype, np.integer)
                or rows[0] < 0 or rows[-1] >= len(case.angles_rad) or np.any(np.diff(rows) <= 0)):
            raise ValueError("expected a nonempty chronological window of projection rows")
        kv = _read_kv(case, rows, self.config.detector_size, self.reference.device)
        mean, log_variance = self(kv)
        return PreciseSequence(mean, (0.5 * log_variance).exp(), self.warp(mean))

    @torch.no_grad()
    def render_phase(self, case, phase_label):
        """Average posterior-mean DVFs for the requested bin and warp planning CT."""
        if phase_label not in self.prior.phase_labels:
            raise ValueError(f"unknown phase label {phase_label}")
        phase_index = self.prior.phase_labels.index(phase_label)
        rows = np.flatnonzero(self._phases(case) == phase_index)
        if not len(rows):
            raise ValueError(f"no projected phase label {phase_label} in this series")
        total = torch.zeros_like(self.planning_means[phase_index])
        gap = self.config.projection_gap
        for row in rows:
            history = row - gap * np.arange(self.config.sequence_length - 1, -1, -1)
            history = history[history >= 0]
            kv = _read_kv(case, history, self.config.detector_size, self.reference.device)
            mean, _ = self(kv)
            total += mean[-1]
        return self.warp(total / len(rows))


def _read_kv(case, rows, detector_size, device):
    import cv2

    clahe = cv2.createCLAHE(clipLimit=5, tileGridSize=(3, 3))
    fields = [_contrast_image(view, clahe) for view in case.read_views(rows)]
    if fields[0].shape != (detector_size, detector_size):
        fields = [cv2.resize(view, (detector_size, detector_size), interpolation=cv2.INTER_AREA)
                  for view in fields]
    return torch.as_tensor(np.stack(fields), dtype=torch.float32, device=device).unsqueeze(1)


def _scan_views(case):
    for first in range(0, len(case.angles_rad), 32):
        yield from case.read_views(np.arange(first, min(first + 32, len(case.angles_rad))))


def _phase_indices(case, config):
    if config.phase_source == "simulation_labels":
        mapping = {label: idx for idx, label in enumerate(case.phase_labels)}
        return np.asarray([mapping[label] for label in case.state_labels], dtype=np.int64)
    _, phase = amsterdam_shroud_phases(
        _scan_views(case), bins=len(case.phase_labels), phase_offset_cycles=config.phase_offset_cycles,
        unsharp_window=config.shroud_unsharp_window, maximum_shift=config.shroud_maximum_shift,
    )
    return phase


def _drr(case, volume, row, detector_size, recompute=False):
    native = tuple(case.geometry["nDetector"])
    shape = (detector_size, detector_size)
    row = int(row)

    def trace(grid):
        if native == shape:
            return case.project(grid, [row], backend="pytorch")[0]
        geometry = dict(case.geometry, nDetector=shape)
        geometry["dDetector"] = tuple(
            length * spacing / detector_size for length, spacing in zip(native, case.geometry["dDetector"])
        )
        return project_volume(grid, geometry, case.angles_rad[row:row + 1], backend="pytorch")[0]

    return checkpoint(trace, volume, use_reentrant=False) if recompute else trace(volume)


def fit_precise4d(case, prior, config=None, device="cpu"):
    """Fit on one early scan or a list of early treatment fractions from one subject."""
    if not isinstance(prior, PrecisePrior):
        raise ValueError("4D-Precise requires an independent PrecisePrior")
    config = config or Precise4DConfig()
    cases = tuple(case) if isinstance(case, (tuple, list)) else (case,)
    if not cases:
        raise ValueError("at least one treatment fraction is required")
    windows, phases = [], []
    for scan in cases:
        prior.validate_case(scan)
        windows.append(sequence_windows(len(scan.angles_rad), config.sequence_length, config.projection_gap))
        phases.append(_phase_indices(scan, config))
    sequences = [(scan, index) for scan, group in enumerate(windows) for index in range(len(group))]
    rng = np.random.default_rng(config.seed)
    device = torch.device(device)
    monte_carlo = torch.Generator(device=device).manual_seed(config.seed)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(config.seed)
        model = Precise4D(prior, config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    bone = model.reference * model.bone_mask
    roi_cache = [{} for _ in cases]

    for epoch in range(config.epochs):
        sampling = rng.permutation(len(sequences))[:config.steps_per_epoch]
        totals = torch.zeros(5, device=device)
        for offset in sampling:
            scan_index, window_index = sequences[offset]
            scan = cases[scan_index]
            rows = windows[scan_index][window_index]
            kv = _read_kv(scan, rows, config.detector_size, device)
            posterior, log_variance = model(kv)
            means = model.planning_means[phases[scan_index][rows].tolist()]
            kl = displacement_kl(posterior, log_variance, means)
            components = torch.zeros(3, device=device)
            for _ in range(config.monte_carlo_samples):
                noise = torch.randn(posterior.shape, dtype=posterior.dtype, device=device, generator=monte_carlo)
                fields = posterior + (0.5 * log_variance).exp() * noise
                for index, row in enumerate(rows):
                    if row not in roi_cache[scan_index]:
                        bone_projection = _drr(scan, bone, row, config.detector_size)
                        roi_cache[scan_index][row] = _bone_roi(bone_projection, config.roi_trim_fraction).cpu()
                    roi = roi_cache[scan_index][row].to(device)
                    drr = _drr(scan, model.warp(fields[index]), row, config.detector_size,
                               recompute=config.checkpoint_drr)
                    structural = 1 - _masked_gradient_ssim(torch.exp(-drr), kv[index, 0], roi)
                    bone_shift = torch.linalg.vector_norm(fields[index], dim=-1)
                    bone_prior = torch.linalg.vector_norm(means[index], dim=-1)
                    bone_error = ((bone_shift - bone_prior).square() * model.bone_mask).sum()
                    bone_error = bone_error / model.bone_mask.sum().clamp_min(1)
                    smooth = _smoothness(fields[index], prior.voxel_spacing_zyx_mm)
                    components = components + torch.stack((structural, bone_error, smooth))
            structural, bone_error, smooth = components / (len(rows) * config.monte_carlo_samples)
            objective = structural + kl + config.bone_weight * bone_error + config.smooth_weight * smooth
            optimizer.zero_grad(set_to_none=True)
            objective.backward()
            optimizer.step()
            totals += torch.stack((objective, structural, kl, bone_error, smooth)).detach()
        losses = (totals / len(sampling)).cpu().tolist()
        if not np.all(np.isfinite(losses)):
            raise FloatingPointError("non-finite 4D-Precise loss")
        model.history.append(dict(epoch=epoch + 1, steps=len(sampling), loss=losses[0],
                                  structural=losses[1], kl=losses[2], bone=losses[3], smooth=losses[4]))
    return model.eval()
