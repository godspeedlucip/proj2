"""Low spatial frequency correction using only full observed image volumes.

The coarse branch complements the halo-cropped motion refiner: full-field
context is available without reference PAR, projection contributions or GT at
inference. GT labels can only form pooled residual training targets.
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .observed_refiner import ResidualUNet, highpass, ordered_phase_resample
from .phase_data_v2 import SCALE

COARSE_SCHEMA = "observed_coarse_volume_v1_no_par"
COARSE_FACTOR = 4
COARSE_FIELDS = {"parent", "sparse", "static", "target", "weight"}


def pool_blocks(a, factor=COARSE_FACTOR):
    a = np.asarray(a, np.float32)
    if a.ndim != 3 or not isinstance(factor, int) or factor < 1:
        raise ValueError("Expected ZYX and positive integer factor")
    pad = tuple((0, (-n) % factor) for n in a.shape)
    if any(p[1] for p in pad):
        a = np.pad(a, pad, mode="edge")
    z, y, x = (n // factor for n in a.shape)
    return a.reshape(z, factor, y, factor, x, factor).mean(axis=(1, 3, 5), dtype=np.float32)


def pooled_observed_target(parent, target, valid, factor=COARSE_FACTOR):
    if parent.shape != target.shape or target.shape != valid.shape:
        raise ValueError("Invalid labelled shape")
    p = pool_blocks(parent, factor)
    w = pool_blocks(valid, factor)
    residual = pool_blocks(np.where(valid, target - parent, 0), factor)
    return p, p + residual / np.maximum(w, 1e-8), w


def upsample_correction(delta, shape, factor=COARSE_FACTOR):
    if delta.ndim != 3 or delta.shape != tuple((n + factor - 1) // factor for n in shape):
        raise ValueError("Bad coarse correction grid")
    dense = F.interpolate(
        delta[None, None].float(),
        size=tuple(n * factor for n in delta.shape),
        mode="trilinear",
        align_corners=False,
    )[0, 0]
    return dense[tuple(slice(0, n) for n in shape)]


def sample_coarse_correction(delta, origin, core, factor=COARSE_FACTOR):
    """Exact trilinear crop of a coarse residual without allocating the full grid."""
    if delta.ndim != 4 or len(origin) != 3 or len(core) != 3:
        raise ValueError("Expected [K,Z,Y,X] and crop geometry")
    axes = [
        (torch.arange(a, a + n, device=delta.device, dtype=torch.float32) + 0.5) * 2 / (c * factor) - 1
        for a, n, c in zip(origin, core, delta.shape[-3:])
    ]
    grid = (
        torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).flip(-1)[None].expand(len(delta), *core, 3)
    )
    return F.grid_sample(
        delta[:, None].float(), grid, mode="bilinear", padding_mode="border", align_corners=False
    )[:, 0]


def coarse_coordinates(shape, factor=COARSE_FACTOR):
    v = [
        2
        * (np.arange((n + factor - 1) // factor, dtype=np.float32) * factor + (factor - 1) * 0.5)
        / max(n - 1, 1)
        - 1
        for n in shape
    ]
    return np.stack(np.meshgrid(*v, indexing="ij"), 0)


class CoarseObservedRefiner(nn.Module):
    def __init__(self, width=24, max_residual=0.35, architecture="mean"):
        super().__init__()
        if width < 8 or max_residual <= 0 or architecture not in ("mean", "dense_temporal"):
            raise ValueError("Invalid coarse architecture")
        self.max_residual = float(max_residual)
        self.architecture = architecture
        extra = 22 if architecture == "dense_temporal" else 0
        self.common_net = ResidualUNet(13 + extra, max(8, width // 2))
        self.phase_net = ResidualUNet(21 + extra, width)

    def forward(self, parent, sparse, static, targets, coords, *, return_components=False):
        if (
            parent.ndim != 4
            or sparse.shape != parent.shape
            or static.shape != parent.shape[1:]
            or coords.shape != (3, *static.shape)
        ):
            raise ValueError("Invalid coarse observations")
        idx = torch.as_tensor(targets, device=parent.device, dtype=torch.long)
        t = len(parent)
        if not len(idx) or t < 2 or bool(((idx < 0) | (idx >= t)).any()):
            raise ValueError("Invalid phase selection")
        parent, sparse, static, coords = (v.float() for v in (parent, sparse, static, coords))
        mp, ms = parent.mean(0), sparse.mean(0)
        ps = (parent.var(0, unbiased=False) + 1e-8).sqrt()
        ss = (sparse.var(0, unbiased=False) + 1e-8).sqrt()

        def hp(v):
            return highpass(v[:, None])[:, 0]

        common = torch.cat(
            (
                torch.stack(
                    (
                        mp,
                        ms,
                        static,
                        (ms - mp) * 4,
                        (static - mp) * 4,
                        ps * 8,
                        ss * 4,
                        hp(mp[None])[0],
                        hp(ms[None])[0],
                        hp(static[None])[0],
                    )
                ),
                coords,
            ),
            0,
        )[None]
        if self.architecture == "dense_temporal":
            ordered_p = ordered_phase_resample(parent, 11)
            ordered_s = ordered_phase_resample(sparse, 11)
            common = torch.cat((common, ((ordered_p - mp) * 8)[None], ((ordered_s - ms) * 4)[None]), 1)
        shared = self.max_residual * 0.7 * torch.tanh(self.common_net(common)[0, 0].float())
        p, s = parent[idx], sparse[idx]
        st = static.expand_as(p)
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
                (mp - p) * 8,
                (ms - s) * 4,
                ps.expand_as(p) * 8,
                ss.expand_as(p) * 4,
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
        f = torch.cat((f, coords[None].expand(len(idx), *coords.shape)), 1)
        if self.architecture == "dense_temporal":
            f = torch.cat((f, (ordered_p[None] - p[:, None]) * 8, (ordered_s[None] - s[:, None]) * 4), 1)
        delta = self.max_residual * torch.tanh(self.phase_net(f)[:, 0].float())
        pred = p + shared + delta
        return (pred, shared, delta) if return_components else pred


def initialize_dense_coarse(model, source):
    if model.architecture != "dense_temporal":
        raise ValueError("Requires dense coarse")
    cur = model.state_dict()
    expand = {
        "common_net.stem.weight",
        "common_net.direct.weight",
        "phase_net.stem.weight",
        "phase_net.direct.weight",
    }
    if set(cur) != set(source):
        raise ValueError("Incompatible coarse state")
    for k in cur:
        old = source[k]
        if k in expand:
            if (
                cur[k].shape[1] != old.shape[1] + 22
                or cur[k].shape[:1] + cur[k].shape[2:] != old.shape[:1] + old.shape[2:]
            ):
                raise ValueError("Coarse input expansion mismatch")
            cur[k].zero_()
            cur[k][:, : old.shape[1]].copy_(old)
        else:
            if cur[k].shape != old.shape:
                raise ValueError("Coarse state shape mismatch")
            cur[k] = old
    model.load_state_dict(cur, strict=True)


class CoarseResidualEnsemble(nn.Module):
    """Normalized nonnegative fusion of independently observed coarse residuals."""

    def __init__(self, models, weights):
        super().__init__()
        weights = list(weights)
        if (
            len(models) < 2
            or len(weights) != len(models)
            or any(not np.isfinite(w) or w < 0 for w in weights)
            or sum(weights) <= 0
        ):
            raise ValueError("Invalid coarse residual ensemble")
        self.models = nn.ModuleList(models)
        self.weights = tuple(float(w / sum(weights)) for w in weights)

    def forward(self, parent, sparse, static, targets, coords):
        base = parent[targets]
        delta = torch.zeros_like(base, dtype=torch.float32)
        for model, weight in zip(self.models, self.weights):
            if weight:
                delta += (model(parent, sparse, static, targets, coords) - base).float() * weight
        return base + delta


@torch.no_grad()
def predict_coarse_volume(model, arrays, *, device="cuda", target_batch=2, amp=True):
    """Full normalized residual only, from the same three observed arrays as fine MARVEL."""
    if set(arrays) != {"parent", "sparse", "static"}:
        raise ValueError("Coarse inference accepts observations only")
    p, s, st = (arrays[k] for k in ("parent", "sparse", "static"))
    if p.ndim != 4 or p.shape != s.shape or st.shape != p.shape[1:] or target_batch < 1:
        raise ValueError("Invalid coarse observations")
    dev = torch.device(device)
    shape = p.shape[1:]
    pc = torch.as_tensor(np.stack([pool_blocks(x) for x in p]), device=dev)
    sc = torch.as_tensor(np.stack([pool_blocks(x) for x in s]), device=dev)
    prior = torch.as_tensor(pool_blocks(st), device=dev)
    coords = torch.as_tensor(coarse_coordinates(shape), device=dev)
    out = np.empty(p.shape, np.float32)
    model.eval()
    for j in range(0, len(p), target_batch):
        ids = list(range(j, min(j + target_batch, len(p))))
        with torch.autocast(dev.type, dtype=torch.float16, enabled=amp and dev.type == "cuda"):
            pred = model(pc, sc, prior, ids, coords)
        delta = pred - pc[ids]
        if not torch.isfinite(delta).all():
            raise FloatingPointError("Nonfinite coarse correction")
        for i, t in enumerate(ids):
            out[t] = upsample_correction(delta[i], shape).cpu().numpy()
    return out


class CoarseBank:
    def __init__(self, path, provenance):
        self.path = Path(path)
        with h5py.File(self.path, "r") as f:
            self.meta = json.loads(f.attrs["recipe"])
            m = self.meta
            if (
                set(f) != COARSE_FIELDS
                or m["schema"] != COARSE_SCHEMA
                or m["factor"] != COARSE_FACTOR
                or m["parent_sha256"] != provenance["checkpoint_sha256"]
                or m["calibration_sha256"] != provenance["calibration_sha256"]
                or m["split"] not in ("train", "val")
            ):
                raise ValueError("Invalid strict coarse bank")
            shape = tuple((n + COARSE_FACTOR - 1) // COARSE_FACTOR for n in m["full_shape"])
            seq = (len(m["phases"]), *shape)
            if f["static"].shape != shape or any(
                f[k].shape != seq for k in ("parent", "sparse", "target", "weight")
            ):
                raise ValueError("Bad coarse shape")

    def load(self):
        with h5py.File(self.path, "r") as f:
            data = {k: np.asarray(f[k], np.float32) for k in COARSE_FIELDS}
        data["coords"] = coarse_coordinates(self.meta["full_shape"])
        return data


def pack_coarse_bank(scan, path, provenance):
    path = Path(path)
    if (
        scan.split not in ("train", "val")
        or scan.report["parent_sha256"] != provenance["checkpoint_sha256"]
        or scan.report["calibration_sha256"] != provenance["calibration_sha256"]
    ):
        raise ValueError("Wrong coarse source")
    if path.exists():
        return CoarseBank(path, provenance)
    temp = path.with_suffix(".partial")
    shape = tuple((n + COARSE_FACTOR - 1) // COARSE_FACTOR for n in scan.shape)
    meta = dict(
        schema=COARSE_SCHEMA,
        case=scan.cid,
        split=scan.split,
        full_shape=list(scan.shape),
        phases=list(scan.phases),
        factor=COARSE_FACTOR,
        parent_sha256=scan.report["parent_sha256"],
        calibration_sha256=scan.report["calibration_sha256"],
        baseline_mse=scan.report["metrics"]["mse"],
    )
    with (
        h5py.File(scan.case, "r") as a,
        h5py.File(scan.parent_file, "r") as b,
        h5py.File(temp, "w") as out,
    ):
        out.attrs["recipe"] = json.dumps(meta, sort_keys=True)
        out.create_dataset("static", data=pool_blocks(a["prior"][:] / SCALE), compression="lzf")
        ds = {
            k: out.create_dataset(
                k,
                shape=(len(scan.phases), *shape),
                dtype="float32",
                chunks=(1, *shape),
                compression="lzf",
            )
            for k in ("parent", "sparse", "target", "weight")
        }
        for i in range(len(scan.phases)):
            # Only independent frozen parent and allowlisted observed image/label fields.
            parent = b["parent"][i].astype(np.float32, copy=False)
            target = a["target"][i].astype(np.float32, copy=False) / SCALE
            mask = a["valid_mask"][i].astype(bool, copy=False)
            p, y, w = pooled_observed_target(parent, target, mask)
            ds["parent"][i] = p
            ds["target"][i] = y
            ds["weight"][i] = w
            del parent, target, mask, p, y, w
            ds["sparse"][i] = pool_blocks(a["cbct"][i] / SCALE)
        out.flush()
    temp.replace(path)
    return CoarseBank(path, provenance)
