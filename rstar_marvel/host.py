from __future__ import annotations

from dataclasses import dataclass
import hashlib
from itertools import product
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from rstar4d.inference.sliding_window import gaussian_weight, starts
from rstar4d.models.model import forward_volume, model_from_checkpoint
from rstar4d.training.checkpoint import load_checkpoint


@dataclass(frozen=True)
class Ablation:
    use_stam: bool = True
    use_pida: bool = True

    def __post_init__(self):
        if type(self.use_stam) is not bool or type(self.use_pida) is not bool:
            raise ValueError("Ablation switches must be Boolean")
        if not (self.use_stam or self.use_pida):
            raise ValueError("Choose G1, G2 or G3")

    @property
    def group(self):
        return "G1" if self.use_stam and self.use_pida else "G2" if self.use_stam else "G3"


def validate_parent(checkpoint):
    if checkpoint.get("stage") != 2:
        raise ValueError("A versioned Stage II parent is required")
    pida = checkpoint.get("pida_da")
    if not isinstance(pida, dict) or pida.get("enabled") is not True:
        raise ValueError("The complete parent must have PIDA enabled")
    if pida.get("fusion") not in ("concat", "residual"):
        raise ValueError("Unsupported PIDA fusion")
    stam = checkpoint.get("stam") or {}
    mode = stam.get("architecture", {}).get("mode")
    if mode != "joint" or checkpoint.get("config", {}).get("stam", {}).get("mode", mode) != mode:
        raise ValueError("PIDA parent requires consistent joint STAM metadata")
    normalization = checkpoint.get("normalization")
    if not isinstance(normalization, dict) or any(
        not isinstance(normalization.get(key), (int, float)) or not math.isfinite(normalization[key])
        for key in ("offset", "scale")
    ) or normalization["scale"] <= 0:
        raise ValueError("Parent normalization requires finite offset and positive scale")
    return normalization


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class FrozenParent(nn.Module):
    def __init__(self, model, normalization, *, ablation=Ablation(), provenance=None):
        super().__init__()
        self.model = model.requires_grad_(False).eval()
        self.normalization = dict(normalization)
        self.ablation = ablation
        self.provenance = dict(provenance or {})
        self.train(False)

    def train(self, mode=True):
        """Prevent enclosing training loops from putting the parent in training mode."""
        return super().train(False)

    def normalize(self, values):
        return (values + self.normalization["offset"]) / self.normalization["scale"]

    def denormalize(self, values):
        return values * self.normalization["scale"] - self.normalization["offset"]

    @staticmethod
    def _sequence(prior, cbct):
        if prior.shape == (cbct.shape[0], *cbct.shape[2:]):
            return prior[:, None].expand_as(cbct)
        if prior.shape == cbct.shape:
            return prior
        raise ValueError("Prior must match [B,Z,Y,X] or [B,T,Z,Y,X]")

    def forward(self, cbct, prior, *, reference=None):
        """Input values are calibrated. Return normalized [B,1,T,Z,Y,X]."""
        if cbct.ndim != 5 or cbct.shape[1] < 2:
            raise ValueError("Expected [B,T,Z,Y,X] sparse FDK")
        primary = self._sequence(prior, cbct)
        inputs = torch.stack((self.normalize(cbct), self.normalize(primary)), dim=1)
        if self.ablation.group == "G1" and reference is None:
            return forward_volume(self.model, inputs)
        reference_channel = None
        if reference is not None:
            if not self.ablation.use_pida:
                raise ValueError("PIDA reference requires PIDA enabled")
            reference_channel = self.normalize(self._sequence(reference, cbct))[:, None]
        return forward_volume(_Stage2Route(self.model, self.ablation, reference_channel), inputs)


class _Stage2Route:
    """Stage II ablation with the parent encoder, decoder, and loaded fusion weights."""
    stage = 2

    def __init__(self, model, ablation, reference):
        self.model = model
        self.ablation = ablation
        self.reference = reference

    def __call__(self, inputs):
        model = self.model
        x, x1, query = model._encode_to_conv3(inputs)
        x2 = model._refine_conv3(query)
        x3 = model.conv4(x2)
        x3 = model.conv4_3(model.conv4_2(x3)) + x3
        if self.ablation.use_stam:
            x3 = model.stam(x3)
        context = model.conv5(x3)
        if self.ablation.use_pida:
            reference = inputs
            if self.reference is not None:
                shape = self.reference.shape
                padding = [value for actual, wanted in reversed(tuple(zip(shape[-3:], inputs.shape[-3:])))
                           for value in (0, wanted - actual)]
                channel = F.pad(self.reference.reshape(shape[0], shape[2], *shape[-3:]),
                                padding, mode="replicate")[:, None]
                reference = torch.cat((torch.zeros_like(channel), channel), dim=1)
            key, value = model._prior_features(reference)
            aligned = model.pida_da.forward_volume(query, key, value, context)
        else:
            aligned = torch.zeros_like(x2)
        skip = (context, x2 + aligned) if model.pida_da.fusion == "residual" else (context, x2, aligned)
        decoded = model.conv5_3(model.conv5_2(torch.cat(skip, dim=1))) + context
        decoded = model.conv6(decoded)
        decoded = model.conv6_3(model.conv6_2(torch.cat((decoded, x1), dim=1))) + decoded
        decoded = model.conv7(decoded)
        decoded = model.conv7_3(model.conv7_2(torch.cat((decoded, x), dim=1))) + decoded
        return model.conv8(decoded)


def load_parent(path, *, ablation=Ablation(), device="cpu", intensity_domain=None):
    fingerprint = sha256(path)
    checkpoint = load_checkpoint(path, require_training=False)
    if sha256(path) != fingerprint:
        raise RuntimeError("Parent checkpoint changed while loading")
    normalization = validate_parent(checkpoint)
    model = model_from_checkpoint(checkpoint)
    snapshot = checkpoint.get("data_snapshot")
    domain = checkpoint.get("intensity_domain")
    if domain is None and isinstance(snapshot, dict):
        domain = snapshot.get("intensity_domain")
    if intensity_domain is not None and domain is not None and intensity_domain != domain:
        raise ValueError("Parent and input intensity domains disagree")
    provenance = {
        "sha256": fingerprint, "stage": checkpoint["stage"], "run_id": checkpoint.get("run_id"),
        "normalization": normalization, "intensity_domain": domain, "stam": checkpoint["stam"],
        "pida_da": checkpoint["pida_da"], "initialization": checkpoint.get("initialization"),
        "data_snapshot": snapshot,
    }
    return FrozenParent(model, normalization, ablation=ablation, provenance=provenance).to(device)


def predict_host(parent, cbct, prior, *, reference=None, tile=None, overlap=(0, 0, 0), amp=False):
    """Return calibrated predictions. Tile only spatial axes, preserving all phases."""
    prior = parent._sequence(prior, cbct)
    if reference is not None:
        reference = parent._sequence(reference, cbct)
    device = next(parent.parameters()).device

    def run(sparse, primary, ref):
        with torch.no_grad(), torch.autocast(device.type, enabled=amp and device.type == "cuda"):
            result = parent(sparse.to(device), primary.to(device), reference=None if ref is None else ref.to(device))
        if not bool(torch.isfinite(result).all()):
            raise FloatingPointError("Nonfinite parent prediction")
        return result.float().to(cbct.device)

    if tile is None:
        return parent.denormalize(run(cbct, prior, reference))
    if len(tile) != 3 or len(overlap) != 3:
        raise ValueError("Spatial tile and overlap require three dimensions")
    shape = cbct.shape[-3:]
    positions = [starts(n, k, o, alignment) for n, k, o, alignment in zip(shape, tile, overlap, (2, 8, 8))]
    result = torch.zeros((cbct.shape[0], 1, *cbct.shape[1:]), device=cbct.device)
    denominator = torch.zeros(shape, device=cbct.device)
    weight = torch.from_numpy(gaussian_weight(tile)).to(cbct.device)
    for origin in product(*positions):
        spatial = tuple(slice(start, min(start + width, n)) for start, width, n in zip(origin, tile, shape))
        extents = tuple(part.stop - part.start for part in spatial)
        local = tuple(slice(0, n) for n in extents)
        padding = [part for width, n in reversed(tuple(zip(tile, extents))) for part in (0, width - n)]

        def extract(values):
            if values is None:
                return None
            block = values[(...,) + spatial]
            return F.pad(block, padding, mode="replicate") if any(padding) else block

        output = run(extract(cbct), extract(prior), extract(reference))
        result[(...,) + spatial] += output[(...,) + local] * weight[local]
        denominator[spatial] += weight[local]
    if not bool((denominator > 0).all()):
        raise RuntimeError("Spatial tiling left uncovered voxels")
    return parent.denormalize(result / denominator)
