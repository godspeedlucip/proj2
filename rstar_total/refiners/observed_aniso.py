"""Anisotropic full-cross-section image context; no projection/PAR data.

Resample observed images by (4,2,2) in ZYX, preserving twice the in-plane
resolution of the existing isotropic coarse stage. The network sees complete
XY planes with bounded Z slabs and fixed supervision cores.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.nn import functional as F

from .observed_encoding import HALF_ENCODING, encode_image_half
from .phase_data_v2 import SCALE
from .phase_inference_v2 import tile_origins

ANISO_FACTOR = (4, 2, 2)
ANISO_SCHEMA = "observed_anisotropic_context_v1_no_par"
ANISO_FIELDS = {"parent", "sparse", "static", "residual", "weight"}


def pool_aniso(a, factor=ANISO_FACTOR):
    a = np.asarray(a, np.float32)
    factor = tuple(factor)
    if a.ndim != 3 or len(factor) != 3 or any(not isinstance(k, int) or k < 1 for k in factor):
        raise ValueError("Invalid anisotropic pool")
    pad = tuple((0, (-n) % k) for n, k in zip(a.shape, factor))
    if any(p[1] for p in pad):
        a = np.pad(a, pad, mode="edge")
    z, y, x = (n // k for n, k in zip(a.shape, factor))
    fz, fy, fx = factor
    return a.reshape(z, fz, y, fy, x, fx).mean(axis=(1, 3, 5), dtype=np.float32)


def pooled_aniso_target(parent, target, valid, *, factor=ANISO_FACTOR):
    if parent.shape != target.shape or parent.shape != valid.shape or not 0 < np.prod(factor) <= 255:
        raise ValueError("Invalid labelled shape or count geometry")
    p = pool_aniso(parent, factor)
    w = pool_aniso(valid, factor)
    count = np.rint(w * np.prod(factor)).astype(np.uint8)
    residual = pool_aniso(np.where(valid, target - parent, 0), factor) / np.maximum(w, 1e-8)
    return p, residual, count


def aniso_coordinates(shape, *, factor=ANISO_FACTOR):
    a = [
        2 * (np.arange((n + k - 1) // k, dtype=np.float32) * k + (k - 1) * 0.5) / max(n - 1, 1) - 1
        for n, k in zip(shape, factor)
    ]
    return np.stack(np.meshgrid(*a, indexing="ij"), 0)


def upsample_aniso(delta, shape, *, factor=ANISO_FACTOR):
    if delta.ndim != 3 or delta.shape != tuple((n + k - 1) // k for n, k in zip(shape, factor)):
        raise ValueError("Bad anisotropic correction")
    dense = F.interpolate(
        delta[None, None].float(),
        size=tuple(n * k for n, k in zip(delta.shape, factor)),
        mode="trilinear",
        align_corners=False,
    )[0, 0]
    return dense[tuple(slice(0, n) for n in shape)]


def sample_aniso_correction(delta, origin, core, *, factor=ANISO_FACTOR):
    if delta.ndim != 4 or len(origin) != 3 or len(core) != 3:
        raise ValueError("Expected [K,Z,Y,X] and crop geometry")
    axes = [
        (torch.arange(a, a + n, device=delta.device, dtype=torch.float32) + 0.5) * 2 / (c * k) - 1
        for a, n, c, k in zip(origin, core, delta.shape[-3:], factor)
    ]
    grid = (
        torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).flip(-1)[None].expand(len(delta), *core, 3)
    )
    return F.grid_sample(
        delta[:, None].float(), grid, mode="bilinear", padding_mode="border", align_corners=False
    )[:, 0]


def z_regions(z, origin, core_z, halo_z):
    c = min(z, core_z)
    length = min(z, c + 2 * halo_z)
    start = max(0, min(origin - halo_z, z - length))
    return slice(start, start + length), slice(origin - start, origin - start + c)


@torch.no_grad()
def predict_aniso_grid(model, data, *, target_batch=2, core_z=8, halo_z=4, amp=True):
    if set(data) != {"parent", "sparse", "static", "coords"}:
        raise ValueError("Aniso inference accepts only observed arrays")
    p, s, st, coords = (data[k] for k in ("parent", "sparse", "static", "coords"))
    if (
        p.ndim != 4
        or p.shape != s.shape
        or st.shape != p.shape[1:]
        or coords.shape != (3, *st.shape)
        or min(target_batch, core_z) < 1
        or halo_z < 0
    ):
        raise ValueError("Invalid anisotropic grid")
    t, z, y, x = p.shape
    c = min(z, core_z)
    origins = [o[0] for o in tile_origins((z, y, x), (c, y, x), (0, 0, 0))]
    out = torch.zeros_like(p, dtype=torch.float32)
    denom = torch.zeros(z, device=p.device, dtype=torch.float32)
    model.eval()
    for o in origins:
        reg, center = z_regions(z, o, core_z, halo_z)
        ps = p[:, reg]
        ss = s[:, reg]
        prior = st[reg]
        cc = coords[:, reg]
        for j in range(0, t, target_batch):
            ids = list(range(j, min(j + target_batch, t)))
            with torch.autocast(
                p.device.type, dtype=torch.float16, enabled=amp and p.device.type == "cuda"
            ):
                pred = model(ps, ss, prior, ids, cc)
            d = (pred - ps[ids])[:, center].float()
            if not torch.isfinite(d).all():
                raise FloatingPointError("Nonfinite anisotropic correction")
            out[ids, o : o + c] += d
        denom[o : o + c] += 1
    if (denom <= 0).any():
        raise RuntimeError("Incomplete anisotropic Z coverage")
    return out / denom[None, :, None, None]


@torch.no_grad()
def predict_aniso_volume(
    model, arrays, *, device="cuda", target_batch=2, core_z=8, halo_z=4, amp=True, factor=ANISO_FACTOR
):
    if set(arrays) != {"parent", "sparse", "static"}:
        raise ValueError("Aniso inference accepts only observed arrays")
    p, s, prior = (arrays[k] for k in ("parent", "sparse", "static"))
    shape = p.shape[1:]
    if p.ndim != 4 or p.shape != s.shape or prior.shape != shape:
        raise ValueError("Invalid observations")
    dev = torch.device(device)
    data = dict(
        parent=torch.as_tensor(np.stack([pool_aniso(x, factor) for x in p]), device=dev),
        sparse=torch.as_tensor(np.stack([pool_aniso(x, factor) for x in s]), device=dev),
        static=torch.as_tensor(pool_aniso(prior, factor), device=dev),
        coords=torch.as_tensor(aniso_coordinates(shape, factor=factor), device=dev),
    )
    delta = predict_aniso_grid(
        model, data, target_batch=target_batch, core_z=core_z, halo_z=halo_z, amp=amp
    )
    out = np.empty(p.shape, np.float32)
    for i, x in enumerate(delta):
        out[i] = upsample_aniso(x, shape, factor=factor).cpu().numpy()
    return out


class AnisoBank:
    def __init__(self, path, provenance):
        self.path = Path(path)
        with h5py.File(self.path, "r") as f:
            m = json.loads(f.attrs["recipe"])
            self.meta = m
            if (
                set(f) != ANISO_FIELDS
                or m["schema"] != ANISO_SCHEMA
                or m["factor"] != list(ANISO_FACTOR)
                or m["split"] not in ("train", "val")
                or m["parent_sha256"] != provenance["checkpoint_sha256"]
                or m["calibration_sha256"] != provenance["calibration_sha256"]
            ):
                raise ValueError("Invalid anisotropic bank")
            shape = tuple((n + k - 1) // k for n, k in zip(m["full_shape"], ANISO_FACTOR))
            seq = (len(m["phases"]), *shape)
            if (
                f["static"].shape != shape
                or f["static"].dtype != np.float16
                or any(f[k].shape != seq for k in ("parent", "sparse", "residual", "weight"))
                or any(f[k].dtype != np.float16 for k in ("parent", "sparse", "residual"))
                or f["weight"].dtype != np.uint8
            ):
                raise ValueError("Invalid anisotropic geometry")

    def load(self):
        with h5py.File(self.path, "r") as f:
            d = {k: np.asarray(f[k], np.float32) for k in ANISO_FIELDS}
        if (
            not all(np.isfinite(v).all() for v in d.values())
            or (d["weight"] < 0).any()
            or d["weight"].max() > np.prod(ANISO_FACTOR)
        ):
            raise ValueError("Nonfinite or invalid anisotropic resident bank")
        d["target"] = d["parent"] + d.pop("residual")
        d["weight"] /= np.prod(ANISO_FACTOR)
        d["coords"] = aniso_coordinates(self.meta["full_shape"])
        return d


def pack_aniso_bank(scan, path, provenance, minimum_free=5 * 1024**3, *, arrays=None):
    path = Path(path)
    if (
        scan.split not in ("train", "val")
        or scan.report["parent_sha256"] != provenance["checkpoint_sha256"]
        or scan.report["calibration_sha256"] != provenance["calibration_sha256"]
    ):
        raise ValueError("Invalid anisotropic source")
    if path.exists():
        b = AnisoBank(path, provenance)
        if b.meta.get("encoding") != HALF_ENCODING:
            raise ValueError("Legacy implicit-half anisotropic bank must be regenerated")
        return b
    shape = tuple((n + k - 1) // k for n, k in zip(scan.shape, ANISO_FACTOR))
    seq = (len(scan.phases), *shape)
    # Conservative uncompressed size reservation; never exhaust the shared disk.
    reserve = int(np.prod(seq) * 7 + np.prod(shape) * 2)
    if shutil.disk_usage(path.parent).free < minimum_free + reserve:
        raise RuntimeError("Insufficient safe free space for another anisotropic bank")
    meta = dict(
        schema=ANISO_SCHEMA,
        case=scan.cid,
        split=scan.split,
        full_shape=list(scan.shape),
        phases=list(scan.phases),
        factor=list(ANISO_FACTOR),
        parent_sha256=scan.report["parent_sha256"],
        calibration_sha256=scan.report["calibration_sha256"],
        baseline_mse=scan.report["metrics"]["mse"],
        encoding=HALF_ENCODING,
    )
    tmp = path.with_suffix(".partial")
    if arrays is None:
        arrays = scan.full_arrays()
    if (
        set(arrays) != {"parent", "sparse", "static", "target", "valid"}
        or arrays["static"].shape != scan.shape
        or any(
            arrays[k].shape != (len(scan.phases), *scan.shape)
            for k in ("parent", "sparse", "target", "valid")
        )
    ):
        raise ValueError("Invalid full observed arrays")
    with h5py.File(tmp, "w") as out:
        out.attrs["recipe"] = json.dumps(meta, sort_keys=True)
        st = pool_aniso(arrays["static"])
        out.create_dataset("static", data=encode_image_half(st), compression="lzf")
        ds = {
            k: out.create_dataset(
                k,
                shape=seq,
                dtype=np.uint8 if k == "weight" else np.float16,
                chunks=(1, *shape),
                compression="lzf",
            )
            for k in ("parent", "sparse", "residual", "weight")
        }
        for i in range(len(scan.phases)):
            # Explicit observation/label whitelist, no other acquisition arrays.
            parent = arrays["parent"][i]
            target = arrays["target"][i] / SCALE
            valid = arrays["valid"][i]
            p, r, w = pooled_aniso_target(parent, target, valid)
            del parent, target, valid
            sparse = pool_aniso(arrays["sparse"][i])
            if not all(np.isfinite(v).all() for v in (p, r, sparse)):
                raise ValueError("Nonfinite anisotropic data")
            ds["parent"][i] = encode_image_half(p)
            ds["residual"][i] = encode_image_half(r)
            ds["weight"][i] = w
            ds["sparse"][i] = encode_image_half(sparse)
        out.flush()
    tmp.replace(path)
    return AnisoBank(path, provenance)
