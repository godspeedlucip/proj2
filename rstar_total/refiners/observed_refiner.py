"""MARVEL image-domain motion alignment, with no real PAR at any stage.

The only model observations are frozen parent reconstructions, phase sparse
reconstructions, original static prior, physical spacing and phase/grid
positions. The motion-corrected prior is an image-domain proxy, not measured
PAR and not a physical projection-space reconstruction.
"""

from __future__ import annotations

import statistics

import torch
from torch import nn
from torch.nn import functional as F

from .phase_refiner import ResidualBlock, SpatialBlock, phase_refiner_loss


def highpass(x):
    return (x - F.avg_pool3d(x, 3, stride=1, padding=1, count_include_pad=False)) * 8


def ordered_phase_resample(values, bins=11, dim=0):
    """Normalize the observed ordered-state axis without assuming a cyclic endpoint."""
    dim = dim % values.ndim
    n = values.shape[dim]
    if n < 2 or bins < 2:
        raise ValueError("Need ordered observed phases")
    pos = torch.linspace(0, n - 1, bins, device=values.device, dtype=torch.float32)
    lo = pos.floor().long()
    hi = pos.ceil().long()
    shape = [1] * values.ndim
    shape[dim] = bins
    w = (pos - lo).reshape(shape).to(values.dtype)
    return values.index_select(dim, lo) * (1 - w) + values.index_select(dim, hi) * w


class ResidualUNet(nn.Module):
    def __init__(self, channels, width):
        super().__init__()
        self.stem = nn.Conv3d(channels, width, 1)
        self.high = nn.Sequential(ResidualBlock(width), ResidualBlock(width))
        self.down = nn.Conv3d(width, 2 * width, 1)
        self.mid = nn.Sequential(ResidualBlock(2 * width), ResidualBlock(2 * width))
        self.down2 = nn.Conv3d(2 * width, 3 * width, 1)
        self.low = nn.Sequential(ResidualBlock(3 * width), ResidualBlock(3 * width))
        self.merge1 = nn.Conv3d(5 * width, 2 * width, 1)
        self.dec1 = nn.Sequential(ResidualBlock(2 * width), ResidualBlock(2 * width))
        self.merge2 = nn.Conv3d(3 * width, width, 1)
        self.dec2 = nn.Sequential(ResidualBlock(width), ResidualBlock(width))
        self.head = nn.Conv3d(width, 1, 1)
        self.direct = nn.Conv3d(channels, 1, 3, padding=1)
        for layer in (self.head, self.direct):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        x = x.float().clamp(-8, 8)
        h = self.high(self.stem(x))
        m = self.mid(self.down(F.avg_pool3d(h, 2, stride=2, ceil_mode=True)))
        low = self.low(self.down2(F.avg_pool3d(m, 2, stride=2, ceil_mode=True)))
        low = F.interpolate(low, size=m.shape[-3:], mode="trilinear", align_corners=False)
        m = self.dec1(self.merge1(torch.cat((m, low), 1)))
        m = F.interpolate(m, size=h.shape[-3:], mode="trilinear", align_corners=False)
        return self.head(self.dec2(self.merge2(torch.cat((h, m), 1)))) + self.direct(x)


class ObservedPairRegistration(nn.Module):
    """Coarse correlation matching followed by a warped-feature refinement.

    Pair inputs are only observed image features. Dense pull displacement is
    bounded in physical ZYX millimeters and the self-phase is always identity.
    """

    def __init__(self, width, max_mm):
        super().__init__()
        self.max_mm = float(max_mm)
        self.features = nn.Sequential(SpatialBlock(8, width), ResidualBlock(width), ResidualBlock(width))
        self.coarse = nn.Sequential(
            SpatialBlock(3 * width + 27 + 2, 2 * width),
            ResidualBlock(2 * width),
            ResidualBlock(2 * width),
            SpatialBlock(2 * width, width),
        )
        self.coarse_head = nn.Conv3d(width, 3, 1)
        self.refine = nn.Sequential(
            SpatialBlock(3 * width + 5, 2 * width),
            ResidualBlock(2 * width),
            ResidualBlock(2 * width),
            SpatialBlock(2 * width, width),
        )
        self.refine_head = nn.Conv3d(width, 3, 1)
        for layer in (self.coarse_head, self.refine_head):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    @staticmethod
    def pair(x, idx):
        k, t = len(idx), len(x)
        return (
            x[None].expand(k, *x.shape).flatten(0, 1),
            x[idx, None].expand(k, t, *x.shape[1:]).flatten(0, 1),
        )

    @staticmethod
    def cost(source, target):
        s = F.normalize(source.float(), dim=1, eps=1e-5)
        q = F.normalize(target.float(), dim=1, eps=1e-5)
        z, y, x = s.shape[-3:]
        p = F.pad(s, (1, 1, 1, 1, 1, 1), mode="replicate")
        terms = []
        for dz in range(3):
            for dy in range(3):
                for dx in range(3):
                    terms.append((p[:, :, dz : dz + z, dy : dy + y, dx : dx + x] * q).sum(1))
        return torch.stack(terms, 1).to(source.dtype)

    @staticmethod
    def warp(x, d, spacing):
        with torch.autocast(x.device.type, enabled=False):
            shape = x.shape[-3:]
            axes = [torch.arange(n, device=x.device, dtype=torch.float32) for n in shape]
            base = torch.stack(torch.meshgrid(*axes, indexing="ij"), 0)
            points = base[None] + d.float() / spacing[None, :, None, None, None]
            grid = (
                (
                    (points + 0.5)
                    * 2
                    / x.new_tensor(shape, dtype=torch.float32)[None, :, None, None, None]
                    - 1
                )
                .movedim(1, -1)
                .flip(-1)
            )
            return F.grid_sample(
                x.float(), grid, align_corners=False, mode="bilinear", padding_mode="border"
            ).to(x.dtype)

    def forward(self, parent, sparse, static, spacing, idx):
        t, *shape = parent.shape
        k = len(idx)
        half = tuple(max(2, (n + 1) // 2) for n in shape)
        quarter = tuple(max(2, (n + 3) // 4) for n in shape)
        p, s, st = parent, sparse, static.expand_as(parent)
        x = torch.stack(
            (
                p,
                s,
                st,
                (s - p) * 4,
                (p - p.mean(0)) * 8,
                (s - s.mean(0)) * 4,
                highpass(p[:, None])[:, 0],
                highpass(s[:, None])[:, 0],
            ),
            1,
        )
        h = self.features(F.adaptive_avg_pool3d(x, half))
        low = F.adaptive_avg_pool3d(h, quarter)
        ls, lt = self.pair(low, idx)
        hs, ht = self.pair(h, idx)
        delta = (torch.arange(t, device=p.device)[None] - idx[:, None]).float() / max(t - 1, 1)
        rel = torch.stack((delta, delta.abs()), -1).reshape(k * t, 2, 1, 1, 1)
        coarse_input = torch.cat((ls, lt, lt - ls, self.cost(ls, lt), rel.expand(k * t, 2, *quarter)), 1)
        raw = self.coarse_head(self.coarse(coarse_input)).float()
        raw = F.interpolate(raw, size=half, mode="trilinear", align_corners=False)
        d = self.max_mm * torch.tanh(raw)
        sp = spacing * p.new_tensor([n / hh for n, hh in zip(shape, half)])
        ws = self.warp(hs, d, sp)
        f = torch.cat((ws, ht, ht - ws, d / self.max_mm, rel.expand(k * t, 2, *half)), 1)
        raw = raw + self.refine_head(self.refine(f)).float()
        field = self.max_mm * torch.tanh(
            F.interpolate(raw, size=shape, mode="trilinear", align_corners=False)
        ).reshape(k, t, 3, *shape)
        return (
            field * (torch.arange(t, device=p.device)[None] != idx[:, None])[..., None, None, None, None]
        )


class ObservedMotionRefiner(nn.Module):
    def __init__(
        self, width=24, motion_width=12, max_displacement_mm=4.0, max_residual=0.4, architecture="mean"
    ):
        super().__init__()
        if min(width, motion_width) < 4 or max_displacement_mm <= 0 or max_residual <= 0:
            raise ValueError("Invalid architecture")
        if architecture not in ("mean", "sequence", "registration", "dense_temporal"):
            raise ValueError("Unknown observed architecture")
        self.architecture = architecture
        self.max_displacement_mm = float(max_displacement_mm)
        self.max_residual = float(max_residual)
        self.motion_encoder = nn.Sequential(
            SpatialBlock(5, motion_width), SpatialBlock(motion_width, motion_width)
        )
        self.motion_decoder = nn.Sequential(
            SpatialBlock(3 * motion_width + 2, 2 * motion_width),
            SpatialBlock(2 * motion_width, motion_width),
            nn.Conv3d(motion_width, 3, 1),
        )
        nn.init.zeros_(self.motion_decoder[-1].weight)
        nn.init.zeros_(self.motion_decoder[-1].bias)
        if architecture == "registration":
            self.motion_encoder = ObservedPairRegistration(motion_width, self.max_displacement_mm)
            self.motion_decoder = nn.Identity()
        self.common_net = ResidualUNet(
            13 + (22 if architecture == "dense_temporal" else 0), max(8, width // 2)
        )
        self.phase_net = ResidualUNet(25 + (44 if architecture == "dense_temporal" else 0), width)
        if architecture == "registration":
            gw = max(8, width // 2)
            self.fusion_gate = nn.Sequential(SpatialBlock(25, gw), nn.Conv3d(gw, 1, 1))
            nn.init.zeros_(self.fusion_gate[-1].weight)
            nn.init.constant_(self.fusion_gate[-1].bias, -1.0986122886681098)
        if architecture == "sequence":
            cw = max(8, width // 2)
            self.context_encoder = nn.Sequential(
                SpatialBlock(7, cw), ResidualBlock(cw), ResidualBlock(cw)
            )
            self.context_query = nn.Conv3d(cw, cw, 1)
            self.context_key = nn.Conv3d(cw, cw, 1)
            self.context_phase_bias = nn.Parameter(torch.tensor(0.0))
            self.context_net = ResidualUNet(16 + cw, width)

    def forward(
        self, parent, sparse, static, spacing, targets, coords=None, *, motion=True, refine=True
    ):
        if parent.ndim != 4 or sparse.shape != parent.shape or static.shape != parent.shape[1:]:
            raise ValueError("Need observed [T,Z,Y,X] reconstructions and static [Z,Y,X]")
        t, *shape = parent.shape
        idx = torch.as_tensor(targets, device=parent.device, dtype=torch.long).reshape(-1)
        if (
            t < 2
            or not len(idx)
            or bool(((idx < 0) | (idx >= t)).any())
            or spacing.shape != (3,)
            or not bool((spacing > 0).all())
        ):
            raise ValueError("Invalid observed target or spacing")
        k = len(idx)
        parent, sparse, static, spacing = (x.float() for x in (parent, sparse, static, spacing))
        if coords is None:
            coords = static.new_zeros((3, *shape))
        if tuple(coords.shape) != (3, *shape):
            raise ValueError("Bad coordinate shape")
        # Shared observed sequence encoder, then target/source pair prediction.
        if motion and self.architecture == "registration":
            d = self.motion_encoder(parent, sparse, static, spacing, idx)
        elif motion:
            low_shape = tuple(max(2, (n + s - 1) // s) for n, s in zip(shape, (2, 4, 4)))
            h = torch.stack(
                (
                    parent,
                    sparse,
                    static.expand_as(parent),
                    (sparse - parent) * 4,
                    (parent - parent.mean(0)) * 4,
                ),
                1,
            )
            enc = self.motion_encoder(F.adaptive_avg_pool3d(h, low_shape))
            src = enc[None].expand(k, *enc.shape)
            tar = enc[idx, None].expand_as(src)
            relative = (torch.arange(t, device=parent.device)[None] - idx[:, None]).float() / max(
                t - 1, 1
            )
            rel = torch.stack((relative, relative.abs()), 2)[..., None, None, None].expand(
                k, t, 2, *low_shape
            )
            low = self.motion_decoder(
                torch.cat((tar, src, tar - src, rel), 2).reshape(k * t, -1, *low_shape)
            ).float()
            d = self.max_displacement_mm * torch.tanh(
                F.interpolate(low, size=shape, mode="trilinear", align_corners=False)
            ).reshape(k, t, 3, *shape)
            self_mask = (torch.arange(t, device=parent.device)[None] != idx[:, None]).float()[
                ..., None, None, None, None
            ]
            d = d * self_mask
        else:
            d = parent.new_zeros((k, t, 3, *shape))
        with torch.autocast(device_type=parent.device.type, enabled=False):
            axes = [torch.arange(n, device=parent.device, dtype=torch.float32) for n in shape]
            base = torch.stack(torch.meshgrid(*axes, indexing="ij"), 0)
            points = base[None, None] + d / spacing[None, None, :, None, None, None]
            size = parent.new_tensor(shape)[None, None, :, None, None, None]
            grid = ((points + 0.5) * 2 / size - 1).movedim(2, -1).flip(-1)
            norm0 = (
                ((base + 0.5) * 2 / parent.new_tensor(shape)[:, None, None, None] - 1)
                .movedim(0, -1)
                .flip(-1)
            )
            support_per = ((points >= -1e-5) & (points <= size - 1 + 1e-5)).all(2)
            support = support_per.all(1)
            overflow = (F.relu(-points - 1e-5) + F.relu(points - size + 1 - 1e-5)) * spacing[
                None, None, :, None, None, None
            ]
            obs = torch.stack((parent, sparse), 1)
            orig = F.grid_sample(
                obs,
                norm0[None].expand(t, *norm0.shape),
                mode="bilinear",
                padding_mode="border",
                align_corners=False,
            )
            warp = F.grid_sample(
                obs[None].expand(k, *obs.shape).reshape(k * t, 2, *shape),
                grid.reshape(k * t, *shape, 3),
                mode="bilinear",
                padding_mode="border",
                align_corners=False,
            ).reshape(k, t, 2, *shape)
            # Original/warped sampling differences cancel numerically at identity.
            # Unsupported sources contribute a zero correction, never remove ROI.
            diff = (warp - orig[None]) * support_per[:, :, None]
            mp = parent.mean(0)
            ms = sparse.mean(0)
            aligned = obs.mean(0)[None] + diff.mean(1)
            if self.architecture == "registration":
                aligned = (warp * support_per[:, :, None]).sum(1) / support_per.sum(1).clamp_min(1)[
                    :, None
                ]
            ap, asp = aligned[:, 0], aligned[:, 1]
            delta = diff[:, :, 0].mean(1)
            dynamic = torch.where(support, static[None] + delta, static[None])
            variance = ((warp[:, :, 0] - ap[:, None]).square() * support_per).sum(1) / support_per.sum(
                1
            ).clamp_min(1)
            pstd = (parent.var(0, unbiased=False) + 1e-8).sqrt()
            sstd = (sparse.var(0, unbiased=False) + 1e-8).sqrt()

        def hp(v):
            return highpass(v[:, None])[:, 0]

        shared = torch.zeros_like(static)
        context_aux = {}
        if refine:
            common = torch.cat(
                (
                    torch.stack(
                        (
                            mp,
                            ms,
                            static,
                            (ms - mp) * 4,
                            (static - mp) * 4,
                            pstd * 8,
                            sstd * 4,
                            hp(mp[None])[0],
                            hp(ms[None])[0],
                            hp(static[None])[0],
                        )
                    ),
                    coords.float(),
                ),
                0,
            )[None]
            if self.architecture == "dense_temporal":
                ordered_p = ordered_phase_resample(parent, 11)
                ordered_s = ordered_phase_resample(sparse, 11)
                common = torch.cat(
                    (common, ((ordered_p - mp) * 8)[None], ((ordered_s - ms) * 4)[None]), 1
                )
            shared = self.max_residual * 0.7 * torch.tanh(self.common_net(common)[0, 0].float())
            p, s = parent[idx], sparse[idx]
            st = static.expand_as(p)
            meanp = mp.expand_as(p)
            means = ms.expand_as(p)
            prev = (idx - 1).clamp(0, t - 1)
            nxt = (idx + 1).clamp(0, t - 1)
            rel = (2 * idx.float() / max(t - 1, 1) - 1)[:, None, None, None].expand_as(p)
            f = torch.stack(
                (
                    p,
                    s,
                    st,
                    (s - p) * 4,
                    (st - p) * 4,
                    (meanp - p) * 8,
                    (means - s) * 4,
                    (ap - p) * 8,
                    (asp - s) * 4,
                    (dynamic - st) * 8,
                    pstd.expand_as(p) * 8,
                    sstd.expand_as(p) * 4,
                    (variance + 1e-8).sqrt() * 8,
                    (parent[prev] - p) * 8,
                    (parent[nxt] - p) * 8,
                    (sparse[prev] - s) * 4,
                    (sparse[nxt] - s) * 4,
                    rel,
                    hp(p),
                    hp(s),
                    hp(st),
                    shared.expand_as(p) * 4,
                ),
                1,
            )
            features = torch.cat((f, coords[None].float().expand(k, *coords.shape)), 1)
            if self.architecture == "dense_temporal":
                # Preserve every observed source-state deviation, including
                # the corresponding physically aligned image stack. These
                # are ordinary gated reconstruction images, not projections/PAR.
                aligned_sources = obs[None] + diff
                aligned_p = ordered_phase_resample(aligned_sources[:, :, 0], 11, dim=1)
                aligned_s = ordered_phase_resample(aligned_sources[:, :, 1], 11, dim=1)
                features = torch.cat(
                    (
                        features,
                        (ordered_p[None] - p[:, None]) * 8,
                        (ordered_s[None] - s[:, None]) * 4,
                        (aligned_p - p[:, None]) * 8,
                        (aligned_s - s[:, None]) * 4,
                    ),
                    1,
                )
            residual = self.max_residual * torch.tanh(self.phase_net(features)[:, 0].float())
            pred = p + shared[None] + residual
            if self.architecture == "registration":
                gate = self.fusion_gate(features.clamp(-8, 8))[:, 0].float().sigmoid()
                pred = pred + gate * (ap - p)
                context_aux = {"fusion_gate": gate, "fusion_delta": gate * (ap - p)}
            if self.architecture == "sequence":
                # Select relevant observed source phases spatially, rather than
                # treating every aligned source equally.  No label enters attention.
                low_shape = tuple(max(2, (n + 1) // 2) for n in shape)
                h = torch.stack(
                    (
                        parent,
                        sparse,
                        static.expand_as(parent),
                        (sparse - parent) * 4,
                        (parent - mp) * 8,
                        (sparse - ms) * 4,
                        pstd.expand_as(parent) * 8,
                    ),
                    1,
                )
                enc = self.context_encoder(F.adaptive_avg_pool3d(h, low_shape))
                q = self.context_query(enc[idx]).float()
                key = self.context_key(enc).float()
                logits = (q[:, None] * key[None]).mean(2)
                dist = (torch.arange(t, device=parent.device)[None] - idx[:, None]).abs().float() / max(
                    t - 1, 1
                )
                logits = logits - F.softplus(self.context_phase_bias) * dist[..., None, None, None]
                coarse_weights = logits.softmax(1)
                latent = (coarse_weights[:, :, None] * enc.float()[None]).sum(1) - enc[idx].float()
                latent = F.interpolate(latent, size=shape, mode="trilinear", align_corners=False)
                logits = F.interpolate(
                    logits.flatten(0, 1)[:, None], size=shape, mode="trilinear", align_corners=False
                )[:, 0].reshape(k, t, *shape)
                attention = logits.masked_fill(~support_per, -1e4).softmax(1)
                weighted = (attention[:, :, None] * warp).sum(1)
                cp, cs = weighted[:, 0], weighted[:, 1]
                cstd = ((warp[:, :, 0] - cp[:, None]).square() * attention).sum(1).add(1e-8).sqrt()
                cf = torch.stack(
                    (
                        p,
                        s,
                        st,
                        (pred - p) * 8,
                        (cp - p) * 8,
                        (cs - s) * 4,
                        (cp - ap) * 8,
                        (cs - asp) * 4,
                        cstd * 8,
                        rel,
                        hp(p),
                        hp(s),
                        hp(st),
                    ),
                    1,
                )
                cf = torch.cat((cf, latent, coords[None].float().expand(k, *coords.shape)), 1)
                extra = self.max_residual * 0.5 * torch.tanh(self.context_net(cf)[:, 0].float())
                pred = pred + extra
                context_aux = {"context_attention": attention, "context_residual": extra}
        else:
            pred = dynamic
            residual = torch.zeros_like(pred)
        return pred, {
            "dynamic": dynamic,
            "support": support,
            "fields_mm": d,
            "overflow_mm": overflow,
            "sampling_grid": grid,
            "residual": residual,
            "shared_residual": shared,
            "aligned_parent_mean": ap,
            **context_aux,
        }


def freeze_except_phase_residual(model):
    """Phase-only fine tuning preserves the initialized motion and common correction."""
    if model.architecture != "mean":
        raise ValueError("Phase-only mode requires the mean refiner")
    for name, param in model.named_parameters():
        param.requires_grad_(name.startswith("phase_net."))
    if not any(p.requires_grad for p in model.parameters()):
        raise ValueError("No phase residual parameters")


def freeze_except_context_residual(model):
    """Train only the identity-initialized temporal attention extension."""
    if model.architecture != "sequence":
        raise ValueError("Context-only mode requires the sequence extension")
    for name, param in model.named_parameters():
        param.requires_grad_(name.startswith("context_"))
    if not any(p.requires_grad for p in model.parameters()):
        raise ValueError("No context residual parameters")


def initialize_sequence_context(model, source):
    """Identity extension of a compatible no-PAR mean model; new head is zero."""
    if model.architecture != "sequence":
        raise ValueError("Requires sequence extension")
    current = model.state_dict()
    base = {k for k in current if not k.startswith("context_")}
    if set(source) != base or any(current[k].shape != source[k].shape for k in base):
        raise ValueError("Incompatible mean-model state")
    current.update(source)
    model.load_state_dict(current, strict=True)


def initialize_registration_refiner(model, source):
    """Reuse only compatible observed reconstruction heads; estimate new motion."""
    if model.architecture != "registration":
        raise ValueError("Requires registration architecture")
    current = model.state_dict()
    keys = {k for k in current if k.startswith(("common_net.", "phase_net."))}
    if keys != {k for k in source if k.startswith(("common_net.", "phase_net."))} or any(
        current[k].shape != source[k].shape for k in keys
    ):
        raise ValueError("Incompatible reconstruction heads")
    current.update({k: source[k] for k in keys})
    model.load_state_dict(current, strict=True)


def initialize_dense_temporal(model, source):
    """Identity augmentation of a trained observed mean model with ordered stacks."""
    if model.architecture != "dense_temporal":
        raise ValueError("Requires dense temporal architecture")
    cur = model.state_dict()
    expand = {
        "common_net.stem.weight": 22,
        "common_net.direct.weight": 22,
        "phase_net.stem.weight": 44,
        "phase_net.direct.weight": 44,
    }
    if set(cur) != set(source):
        raise ValueError("Incompatible mean-model key set")
    for name, value in cur.items():
        old = source[name]
        if name in expand:
            if (
                value.shape[1] != old.shape[1] + expand[name]
                or value.shape[:1] + value.shape[2:] != old.shape[:1] + old.shape[2:]
            ):
                raise ValueError("Incompatible dense input expansion")
            value.zero_()
            value[:, : old.shape[1]].copy_(old)
        else:
            if value.shape != old.shape:
                raise ValueError("Incompatible mean-model shape")
            cur[name] = old
    model.load_state_dict(cur, strict=True)


def observed_loss(
    pred,
    aux,
    target,
    roi,
    *,
    spacing,
    source_gt=None,
    shared_target=None,
    prior_weight=0.03,
    alignment_weight=0.08,
    recon_weight=1.0,
    shared_weight=0.3,
    temporal_weight=0.1,
    reference_fields=None,
    field_weight=0.0,
):
    if pred.shape != target.shape or pred.shape != roi.shape or pred.ndim != 4:
        raise ValueError("Expected stacked target predictions and fixed target ROIs")
    if reference_fields is not None and reference_fields.shape != aux["fields_mm"].shape:
        raise ValueError("Bad training-only reference fields")
    losses = []
    reports = []
    for i in range(len(pred)):
        if not bool(roi[i].any()):
            continue
        q = {
            key: aux[key][i]
            for key in ("dynamic", "support", "fields_mm", "overflow_mm", "sampling_grid")
        }
        q["shared_residual"] = aux["shared_residual"]
        loss, rep = phase_refiner_loss(
            pred[i],
            q,
            target[i],
            roi[i],
            spacing=spacing,
            source_gt=source_gt,
            shared_target=shared_target,
            prior_weight=prior_weight,
            alignment_weight=alignment_weight,
            recon_weight=recon_weight,
            shared_weight=shared_weight,
            reference_fields=None if reference_fields is None else reference_fields[i],
            field_weight=field_weight,
        )
        losses.append(loss)
        reports.append(rep)
    if not losses:
        raise ValueError("Empty fixed supervision")
    temporal = pred.sum() * 0
    if temporal_weight and len(pred) > 1:
        common = roi[1:] & roi[:-1]
        if bool(common.any()):
            temporal = ((pred[1:] - pred[:-1]) - (target[1:] - target[:-1])).square()[common].mean()
    report = {name: statistics.mean(r[name] for r in reports) for name in reports[0]}
    report["temporal_mse"] = float(temporal.detach())
    return torch.stack(losses).mean() + temporal_weight * temporal, report


@torch.no_grad()
def target_alignment_sse(source_gt, targets, grid, roi):
    """Validation-only labelled registration score, never a model input."""
    target = source_gt[targets]
    k, t = len(targets), len(source_gt)
    shape = source_gt.shape[1:]
    if grid.shape != (k, t, *shape, 3) or roi.shape != target.shape:
        raise ValueError("Bad alignment evaluation shape")
    source = source_gt.float()[None].expand(k, *source_gt.shape)
    warped = F.grid_sample(
        source.reshape(k * t, 1, *shape),
        grid.reshape(k * t, *shape, 3),
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    ).reshape(k, t, *shape)
    fixed = roi[:, None].expand_as(source)
    before = (source - target[:, None]).square()[fixed].sum()
    after = (warped - target[:, None]).square()[fixed].sum()
    return before, after, int(fixed.sum())


@torch.no_grad()
def update_ema(ema, model, decay):
    if not 0 <= decay < 1:
        raise ValueError("Invalid EMA decay")
    a, b = ema.state_dict(), model.state_dict()
    if a.keys() != b.keys():
        raise ValueError("EMA schema mismatch")
    for k in a:
        if a[k].is_floating_point():
            a[k].lerp_(b[k], 1 - decay)
        else:
            a[k].copy_(b[k])
