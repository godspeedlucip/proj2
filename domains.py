"""FDA draws real and simulated crops in the same physical units as RSTAR."""
from __future__ import annotations

import json
from pathlib import Path
import warnings

import numpy as np
import tifffile as tf

from study import normalized, patch, simulated_input, starts_for_train


class RawPhase:
    """A view of one reconstructed phase, with scanner units converted on read."""
    def __init__(self, path, bounds, scale, offset):
        self.array = np.memmap(path, dtype="<i2", mode="r").reshape(-1, 512, 512)[bounds]
        self.shape = self.array.shape
        self.scale, self.offset = np.float32(scale), np.float32(offset)

    def __getitem__(self, sl):
        return self.array[sl] * self.scale + self.offset


def read_phases(folder, prior):
    """One directory per target. Never guess the scale of an uncalibrated RAW."""
    folder = Path(folder)
    tiffs = sorted(folder.glob("phase_*_reconstruction.tif"))
    raws = sorted(folder.glob("phase_*_512X512X*.raw"))
    if bool(tiffs) == bool(raws):
        raise ValueError(f"{folder}: expected either phase TIFFs or scanner RAWs")
    names = tiffs or raws
    if len(names) < 2 or any(not p.name.startswith(f"phase_{i:02d}_") for i,p in enumerate(names, 1)):
        raise ValueError("Expected consecutive phases starting at 01")
    if tiffs:
        phases = [tf.memmap(p, mode="r") for p in names]
        if any(p.dtype != np.float32 for p in phases):
            raise ValueError("Expected float32 phase TIFFs in inverse mm")
    else:
        root = folder.parent
        doc = json.loads((root / "crop_transform.json").read_text(encoding="utf-8-sig"))
        conversion = doc["intensity_conversion"]
        scale, offset = conversion["scale"], conversion["offset"]
        crop, = [entry for entry in doc["crops"].values()
                 if tuple(entry["output_shape_zyx"]) == prior.shape]
        if (doc["axis_order"] != "ZYX" or any(doc["axis_flips_zyx"]) or doc["resampling"] != "none"
                or doc["source_raw"]["dtype"] != "<i2" or conversion["unit"] != "mm^-1"
                or not np.isfinite([scale, offset]).all() or scale <= 0):
            raise ValueError("Unsupported scanner conversion or axes")
        bounds = tuple(slice(*span) for span in crop["raw_bounds_zyx"])
        check = RawPhase(root / doc["source_raw"]["file"], bounds, scale, offset)
        if check.shape != prior.shape or not np.allclose(check[:], prior, rtol=1e-6, atol=1e-8):
            raise ValueError("The target prior does not match the scanner RAW conversion")
        phases = [RawPhase(p, bounds, scale, offset) for p in names]
    if any(p.shape != prior.shape for p in phases):
        raise ValueError("Target phase and Prior grid mismatch")
    return phases


def domain_crop(prior, phases, sl, phase_index, profile):
    """Both channels from the same scan, spatial crop and physical frame."""
    if phases is None:
        values = prior[sl]
    else:
        values = np.stack([phases[phase_index][sl], prior[sl]])
    return simulated_input(values, profile)


def sample_domains(cases, targets, target_phases, args, norm, device, rng, phase_rng):
    """Unpaired between domains. A real FDK directory enables two-channel alignment."""
    def draw(items, simulated):
        patches = []
        for _ in range(args.domain_batch):
            i = int(rng.integers(len(items)))
            prior = items[i].prior if simulated else items[i]
            phases = None
            if target_phases:
                phases = items[i].phase if simulated else target_phases[i]
            sl = patch(prior.shape, rng, args.depth, args.side)
            # A separate stream keeps all spatial draws matched to the Prior-only arm.
            phase = int(phase_rng.integers(len(phases))) if phases is not None else None
            patches.append(domain_crop(prior, phases, sl, phase, args.sim_input if simulated else "native"))
        return normalized(np.stack(patches), norm, device)
    return draw(cases, True), draw(targets, False)


def intensity_report(cases, targets, target_phases, depth, norm, profile):
    """Deterministic sample of training slabs only. Detect unit mistakes before WGAN steps."""
    def describe(volumes, input_profile="native"):
        slices = starts_for_train(volumes[0].shape[0], depth)
        planes = slices[::max(1, len(slices)//8)][:8]
        values = np.concatenate([np.asarray(v[z, 16:-16:5, 16:-16:5]).ravel()
                                 for v in volumes for z in planes])
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite data in sampled training slabs")
        q = np.percentile(values, [1, 50, 99])
        suspicious = bool(np.percentile(abs(values), 99) > .5 or np.max(abs(values)) < .0005)
        if suspicious:
            warnings.warn(f"Unexpected mu range {q.tolist()}. Check raw units, HU or double normalization",
                          RuntimeWarning, stacklevel=2)
        actual = simulated_input(values, input_profile)
        x = normalized(actual, norm, "cpu").numpy()
        return dict(samples=int(values.size), check_units=suspicious, mu_p01_p50_p99=q.tolist(),
                    negative_fraction=float((values < 0).mean()), zero_fraction=float((values == 0).mean()),
                    normalized_p01_p50_p99=np.percentile(x, [1, 50, 99]).tolist())
    simulated = [dict(prior=describe([v.prior], profile), fdk=describe(v.phase, profile),
                      gt=describe(v.gt)) for v in cases]
    real = []
    for i, prior in enumerate(targets):
        row = dict(prior=describe([prior]))
        if target_phases:
            row["fdk"] = describe(target_phases[i])
        real.append(row)
    return dict(normalization=norm, sim_input=profile,
                fda_input=("phase_prior" if target_phases else "prior") if targets else None,
                simulated=simulated, real=real)
