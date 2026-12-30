"""Phase-aware motion compensation and residual fusion above a frozen parent.

The model takes ONLY observed projection-derived reconstruction and the frozen
parent output. Source/target GT may be used by the training loss, never forward.
All intensity inputs and output are physical attenuation divided by 0.02.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

SCALE = 0.02


class SpatialBlock(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv3d(a, b, (1, 3, 3), padding=(0, 1, 1)),
            nn.LeakyReLU(0.1),
            nn.Conv3d(b, b, (3, 1, 1), padding=(1, 0, 0)),
            nn.LeakyReLU(0.1),
        )

    def forward(self, x):
        return self.layers(x)


class ResidualBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        groups = math.gcd(8, width)
        self.norm = nn.GroupNorm(groups, width)
        self.layers = nn.Sequential(
            nn.Conv3d(width, width, (1, 3, 3), padding=(0, 1, 1)),
            nn.LeakyReLU(0.1),
            nn.Conv3d(width, width, (3, 1, 1), padding=(1, 0, 0)),
        )

    def forward(self, x):
        return x + self.layers(self.norm(x)) * 0.5


class ResidualReconstructor(nn.Module):
    """Difference-scaled inputs, identity skip blocks and a direct linear bypass."""

    def __init__(self, width):
        super().__init__()
        self.stem = nn.Conv3d(18, width, 1)
        self.high = nn.Sequential(ResidualBlock(width), ResidualBlock(width))
        self.down = nn.Conv3d(width, 2 * width, 1)
        self.low = nn.Sequential(
            ResidualBlock(2 * width), ResidualBlock(2 * width), ResidualBlock(2 * width)
        )
        self.merge = nn.Conv3d(3 * width, width, 1)
        self.decode = nn.Sequential(ResidualBlock(width), ResidualBlock(width))
        self.head = nn.Conv3d(width, 1, 1)
        self.direct = nn.Conv3d(18, 1, 3, padding=1)
        for layer in (self.head, self.direct):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, features):
        f = features.float()
        parent, sparse, static = f[:, 0:1], f[:, 1:2], f[:, 2:3]

        # Scale observed difference channels to the same order as absolute
        # attenuation. Suppress very large signed partial-FDK streaks.
        def highpass(x):
            return (x - F.avg_pool3d(x, 3, stride=1, padding=1, count_include_pad=False)) * 8

        x = torch.cat(
            (
                parent,
                (sparse - parent) * 4,
                (static - parent) * 4,
                f[:, 3:5] * 8,
                (f[:, 5:6] + sparse - parent) * 4,
                f[:, 6:9] * 8,
                torch.asinh(f[:, 9:10]),
                (f[:, 10:11] - static) * 2,
                f[:, 11:15],
                highpass(parent),
                highpass(sparse),
                highpass(static),
            ),
            1,
        ).clamp(-8, 8)
        high = self.high(self.stem(x))
        pooled = F.avg_pool3d(high, 2, stride=2, ceil_mode=True)
        low = self.low(self.down(pooled))
        low = F.interpolate(low, size=high.shape[-3:], mode="trilinear", align_corners=False)
        return self.head(self.decode(self.merge(torch.cat((high, low), 1)))) + self.direct(x)


class PhaseRefiner(nn.Module):
    """Shared source-target motion network + per-target reconstruction residual.

    Arbitrary nonempty source phase count, zero target-to-itself field by
    construction. Dense pull fields in ZYX millimeters, physically bounded.
    """

    def __init__(
        self, width=16, motion_width=8, max_displacement_mm=4.0, max_residual=0.35, architecture="plain"
    ):
        super().__init__()
        if min(width, motion_width) < 4 or max_displacement_mm <= 0 or max_residual <= 0:
            raise ValueError("Invalid refiner configuration")
        if architecture not in ("plain", "resnet", "dual_resnet"):
            raise ValueError("Unknown reconstruction architecture")
        self.architecture = architecture
        self.max_displacement_mm = float(max_displacement_mm)
        self.max_residual = float(max_residual)
        self.motion_encoder = nn.Sequential(
            SpatialBlock(4, motion_width), SpatialBlock(motion_width, motion_width)
        )
        self.motion_decoder = nn.Sequential(
            SpatialBlock(3 * motion_width + 2, motion_width * 2),
            SpatialBlock(motion_width * 2, motion_width),
            nn.Conv3d(motion_width, 3, 1),
        )
        nn.init.zeros_(self.motion_decoder[-1].weight)
        nn.init.zeros_(self.motion_decoder[-1].bias)
        if architecture == "plain":
            self.encoder = nn.Sequential(SpatialBlock(15, width), SpatialBlock(width, width))
            self.low = nn.Sequential(SpatialBlock(width, 2 * width), SpatialBlock(2 * width, 2 * width))
            self.decode = nn.Sequential(SpatialBlock(3 * width, width), SpatialBlock(width, width))
            self.head = nn.Conv3d(width, 1, 1)
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)
        else:
            self.residual_net = ResidualReconstructor(width)
        if architecture == "dual_resnet":
            self.shared_net = ResidualReconstructor(max(8, width // 2))

    @staticmethod
    def _calibrate(raw, coefficients):
        physical = raw * SCALE
        result = physical * 0 + float(coefficients[0])
        for c in coefficients[1:]:
            result = result * physical + float(c)
        return torch.where(physical == 0, 0.0, result) / SCALE

    def forward(
        self,
        parent,
        sparse,
        static,
        raw,
        parts,
        fractions,
        spacing,
        coefficients,
        target_index,
        coords=None,
        *,
        motion=True,
        refine=True,
    ):
        if (
            parent.ndim != 4
            or sparse.shape != parent.shape
            or parts.shape != parent.shape
            or static.shape != parent.shape[1:]
            or raw.shape != static.shape
        ):
            raise ValueError("Expected matching [T,Z,Y,X] observed sequences and [Z,Y,X] static volumes")
        t, *shape = parent.shape
        if t < 2 or not 0 <= target_index < t or fractions.shape != (t,) or spacing.shape != (3,):
            raise ValueError("Invalid target phase, fractions or spacing")
        if not bool((fractions > 0).all()) or not bool((spacing > 0).all()):
            raise ValueError("Positive view fractions and grid spacing required")
        parent, sparse, static, raw, parts = (x.float() for x in (parent, sparse, static, raw, parts))
        fractions = fractions.float()
        spacing = spacing.float()
        count_channel = fractions[:, None, None, None].expand_as(parent)
        if coords is None:
            coords = static.new_zeros((3, *shape))
        if tuple(coords.shape) != (3, *shape):
            raise ValueError("Invalid spatial coordinate channels")
        # Motion uses observed parent features, sparse phase FDK, contribution intensity
        # (count-normalized for features only), and true observed view counts.
        h = torch.stack((parent, sparse, parts / count_channel, count_channel * t), 1)
        low_shape = tuple(max(2, (n + k - 1) // k) for n, k in zip(shape, (2, 4, 4)))
        if motion:
            h = F.adaptive_avg_pool3d(h, low_shape)
            enc = self.motion_encoder(h)
            target = enc[target_index : target_index + 1].expand_as(enc)
            relative = (torch.arange(t, device=parent.device, dtype=parent.dtype) - target_index) / max(
                t - 1, 1
            )
            rel = torch.stack((relative, relative.abs()), 1)[:, :, None, None, None].expand(
                t, 2, *low_shape
            )
            low = self.motion_decoder(torch.cat((target, enc, target - enc, rel), 1)).float()
            d = self.max_displacement_mm * torch.tanh(
                F.interpolate(low, size=shape, mode="trilinear", align_corners=False)
            )
            self_mask = torch.ones(t, 1, 1, 1, 1, device=parent.device, dtype=parent.dtype)
            self_mask[target_index] = 0
            d = d * self_mask
        else:
            d = parent.new_zeros((t, 3, *shape))
        # Different interpolation paths are avoided for identity: sample at base
        # and at displaced coordinates, then add only their difference to the full FDK.
        with torch.autocast(device_type=parent.device.type, enabled=False):
            axes = [torch.arange(n, device=parent.device, dtype=torch.float32) for n in shape]
            base = torch.stack(torch.meshgrid(*axes, indexing="ij"), 0)
            points = base[None] + d / spacing[None, :, None, None, None]
            size = parent.new_tensor(shape)[None, :, None, None, None]
            norm = ((points + 0.5) * 2 / size - 1).movedim(1, -1).flip(-1)
            norm0 = ((base[None] + 0.5) * 2 / size - 1).movedim(1, -1).flip(-1).expand_as(norm)
            support_per = ((points >= -1e-5) & (points <= size - 1 + 1e-5)).all(1)
            support = support_per.all(0)
            overflow = (F.relu(-points - 1e-5) + F.relu(points - size + 1 - 1e-5)) * spacing[
                None, :, None, None, None
            ]
            wp = F.grid_sample(
                torch.stack((parts, parent, sparse), 1),
                norm,
                mode="bilinear",
                padding_mode="border",
                align_corners=False,
            )
            origin = F.grid_sample(
                parts[:, None], norm0, mode="bilinear", padding_mode="border", align_corners=False
            )[:, 0]
            delta = (wp[:, 0] - origin).sum(0)
            dynamic = static + (
                self._calibrate(raw + delta, coefficients) - self._calibrate(raw, coefficients)
            )
            dynamic = torch.where(support, dynamic, static)
            support_float = support_per.float()
            denominator = support_float.sum(0).clamp_min(1.0)
            mean_parent = (wp[:, 1] * support_float).sum(0) / denominator
            mean_sparse = (wp[:, 2] * support_float).sum(0) / denominator
            warp_var = ((wp[:, 1] - mean_parent).square() * support_float).sum(0) / denominator
            ref = parent[target_index]
            fdk = sparse[target_index]
            feat = torch.cat(
                (
                    torch.stack(
                        (
                            ref,
                            fdk,
                            static,
                            dynamic - static,
                            mean_parent - ref,
                            mean_sparse - fdk,
                            parent.mean(0) - ref,
                            (parent.var(0, unbiased=False) + 1e-8).sqrt(),
                            (warp_var + 1e-8).sqrt(),
                            parts[target_index] / fractions[target_index],
                            raw,
                            torch.ones_like(ref) * fractions[target_index] * t,
                        )
                    ),
                    coords.float(),
                ),
                0,
            )[None]
        shared = torch.zeros_like(ref)
        if refine:
            if self.architecture == "dual_resnet":
                # A common high-frequency residual from phase-aggregated observations;
                # learned using a separate phase-average residual training target.
                mean_h = parent.mean(0)
                mean_f = sparse.mean(0)
                zero = torch.zeros_like(mean_h)
                shared_feat = torch.cat(
                    (
                        torch.stack(
                            (
                                mean_h,
                                mean_f,
                                static,
                                zero,
                                zero,
                                zero,
                                zero,
                                (parent.var(0, unbiased=False) + 1e-8).sqrt(),
                                (sparse.var(0, unbiased=False) + 1e-8).sqrt(),
                                (parts / count_channel).std(0, unbiased=False),
                                raw,
                                torch.ones_like(mean_h),
                            )
                        ),
                        coords.float(),
                    ),
                    0,
                )[None]
                shared = self.max_residual * 0.6 * torch.tanh(self.shared_net(shared_feat)[0, 0].float())
            if self.architecture == "plain":
                high = self.encoder(feat)
                pooled = F.avg_pool3d(
                    high, kernel_size=tuple(min(n, 2) for n in shape), stride=2, ceil_mode=True
                )
                low = self.low(pooled)
                low = F.interpolate(low, size=shape, mode="trilinear", align_corners=False)
                delta = self.head(self.decode(torch.cat((high, low), 1)))
            else:
                delta = self.residual_net(feat)
            residual = self.max_residual * torch.tanh(delta[0, 0].float())
            prediction = ref + shared + residual
        else:
            residual = torch.zeros_like(ref)
            prediction = dynamic
        return prediction, {
            "dynamic": dynamic,
            "support": support,
            "fields_mm": d,
            "overflow_mm": overflow,
            "sampling_grid": norm,
            "residual": residual,
            "shared_residual": shared,
            "aligned_parent_mean": mean_parent,
        }


def jacobian_determinant(field, spacing):
    """Determinant of pull-map derivative on physical cell corners (ZYX)."""
    if field.ndim != 5 or field.shape[1] != 3 or min(field.shape[-3:]) < 2:
        raise ValueError("Expected fields [T,3,Z,Y,X] with non-singleton axes")
    x = field.float()
    base = x[:, :, :-1, :-1, :-1]
    z = (x[:, :, 1:, :-1, :-1] - base) / spacing[0]
    y = (x[:, :, :-1, 1:, :-1] - base) / spacing[1]
    w = (x[:, :, :-1, :-1, 1:] - base) / spacing[2]
    a, b, c = z[:, 0] + 1, y[:, 0], w[:, 0]
    d, e, f = z[:, 1], y[:, 1] + 1, w[:, 1]
    g, h, i = z[:, 2], y[:, 2], w[:, 2] + 1
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


def phase_bending(field):
    """Ordered min-to-max state sequence; endpoints are not cyclic neighbors."""
    if field.shape[0] < 3:
        return field.sum() * 0
    return (field[2:] - 2 * field[1:-1] + field[:-2]).square().mean()


def phase_refiner_loss(
    pred,
    aux,
    target,
    roi,
    *,
    prior_weight=0.05,
    boundary_weight=0.01,
    smooth_weight=0.0002,
    amplitude_weight=0.00005,
    source_gt=None,
    alignment_weight=0.08,
    spacing=None,
    phase_weight=0.0001,
    jacobian_weight=0.001,
    recon_weight=1.0,
    shared_target=None,
    shared_weight=0.0,
    reference_fields=None,
    field_weight=0.0,
):
    """All supervised terms use the unchanged ROI. GT alignment is training-only."""
    roi = roi.bool()
    if pred.shape != target.shape or pred.shape != roi.shape or not bool(roi.any()):
        raise ValueError("Nonempty fixed target ROI required")
    recon = (pred - target).square()[roi].mean()
    prior = (aux["dynamic"] - target).square()[roi].mean()
    field = aux["fields_mm"]
    out = aux["overflow_mm"].square().sum(1)[:, roi].mean()
    amplitude = field.square().sum(1)[:, roi].mean()
    smooth_values = []
    for i in range(3):
        if field.shape[i + 2] > 1:
            val = torch.diff(field, dim=i + 2)
            if spacing is not None:
                val = val / spacing[i]
            smooth_values.append(val.square().mean())
    smooth = sum(smooth_values) / max(len(smooth_values), 1)
    alignment = pred.sum() * 0
    if source_gt is not None and alignment_weight:
        warped = F.grid_sample(
            source_gt.float()[:, None],
            aux["sampling_grid"],
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )[:, 0]
        alignment = (warped - target[None]).square()[:, roi].mean()
    phase = phase_bending(field)
    det = jacobian_determinant(field, field.new_ones(3) if spacing is None else spacing)
    jacobian = F.relu(0.05 - det).square().mean()
    shared_loss = pred.sum() * 0
    if shared_target is not None and shared_weight:
        if shared_target.shape != target.shape:
            raise ValueError("Invalid shared residual target")
        shared_loss = (aux["shared_residual"] - shared_target).square()[roi].mean()
    reference_loss = pred.sum() * 0
    if reference_fields is not None and field_weight:
        if reference_fields.shape != field.shape:
            raise ValueError("Invalid training-only reference field shape")
        reference_loss = (field - reference_fields.detach()).square().sum(1)[:, roi].mean()
    total = (
        recon_weight * recon
        + prior_weight * prior
        + boundary_weight * out
        + smooth_weight * smooth
        + amplitude_weight * amplitude
        + alignment_weight * alignment
        + phase_weight * phase
        + jacobian_weight * jacobian
        + shared_weight * shared_loss
        + field_weight * reference_loss
    )
    report = {
        "voxel_count": int(roi.sum()),
        "coverage": float(aux["support"][roi].float().mean().detach()),
        "recon_mse": float(recon.detach()),
        "prior_mse": float(prior.detach()),
        "out_of_bounds": float(out.detach()),
        "mean_field_mm": float(field.detach().norm(dim=1).mean()),
        "max_field_mm": float(field.detach().norm(dim=1).max()),
        "alignment_mse": float(alignment.detach()),
        "shared_mse": float(shared_loss.detach()),
        "reference_field_mse": float(reference_loss.detach()),
        "phase_bending": float(phase.detach()),
        "jacobian_nonpositive_fraction": float((det.detach() <= 0).float().mean()),
    }
    return total, report


def restore_motion_state(model, source):
    """Warm-start only the motion estimator from an independently selected prior."""
    current = model.state_dict()
    prefixes = ("motion_encoder.", "motion_decoder.")
    expected = {k for k in current if k.startswith(prefixes)}
    present = {k for k in source if k.startswith(prefixes)}
    if not expected or present != expected:
        raise ValueError("Motion checkpoint schema differs")
    for key in expected:
        if current[key].shape != source[key].shape:
            raise ValueError("Motion checkpoint shape differs")
        current[key] = source[key]
    model.load_state_dict(current, strict=True)
