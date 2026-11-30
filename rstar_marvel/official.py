from __future__ import annotations

from dataclasses import dataclass
import importlib
import math

import numpy as np
import torch
from torch import nn

from .bridge import Grid, PullField, indices, sample
from .windows import WINDOW_COUNT

OFFICIAL_SOURCE = "https://github.com/ZihengD/MARVEL_CardiacCT"


@dataclass(frozen=True)
class InputProtocol:
    """Explicit FDK/PAR scaling and optional model-grid resampling."""
    intensity_scale: float
    par_multiplier: float
    model_grid: Grid | None = None

    def __post_init__(self):
        if any(not math.isfinite(x) or x <= 0 for x in (self.intensity_scale, self.par_multiplier)):
            raise ValueError("MARVEL scaling factors must be finite and positive")

    def pack(self, short_fdk, spar, source_grid=None):
        if short_fdk.ndim != 3 or spar.shape != (WINDOW_COUNT, *short_fdk.shape):
            raise ValueError("Expected ZYX short FDK and twelve time-ordered ZYX PARs")
        volumes = torch.cat((short_fdk[None], spar))
        if self.model_grid is not None and self.model_grid != source_grid:
            if source_grid is None or short_fdk.shape != source_grid.shape:
                raise ValueError("A matching source affine is required for model-grid resampling")
            mapping = short_fdk.new_tensor(np.linalg.solve(source_grid.affine, self.model_grid.affine))
            points = indices(self.model_grid, short_fdk) @ mapping[:3, :3].T + mapping[:3, 3]
            volumes = sample(volumes, points)
        return torch.stack((volumes[:1].expand_as(volumes[1:]), volumes[1:] * self.par_multiplier),
                           dim=0)[None] / self.intensity_scale


def integrate_voxel_displacement(velocity, steps):
    """Scaling and squaring of target-to-source SVF, component order XYZ voxels."""
    if velocity.ndim != 5 or velocity.shape[:2] != (WINDOW_COUNT, 3) or type(steps) is not int or steps < 0:
        raise ValueError("Expected [12,3,Z,Y,X] XYZ SVF and a nonnegative integration count")
    shape = velocity.shape[-3:]
    active = velocity.new_tensor([n > 1 for n in reversed(shape)])[None, :, None, None, None]
    field = velocity * active / (2 ** steps)
    voxel = indices(Grid.diagonal(shape, (1., 1., 1.)), velocity)
    size = velocity.new_tensor(shape)
    for _ in range(steps):
        points = voxel + field.flip(1).movedim(1, -1)
        coords = ((points + .5) * (2 / size) - 1).flip(-1)
        field = field + torch.nn.functional.grid_sample(
            field, coords, padding_mode="border", align_corners=False
        )
    return field


class MotionAdapter(nn.Module):
    """Bind a motion network to an explicitly identified input and field convention."""

    def __init__(self, network, protocol, source, *, field_kind, integration_steps=None, revision=None):
        super().__init__()
        if field_kind not in ("svf_xyz_voxels", "pull_xyz_voxels", "pull_zyx_mm"):
            raise ValueError("Undeclared MARVEL output convention")
        if field_kind == "svf_xyz_voxels" and (type(integration_steps) is not int or integration_steps < 0):
            raise ValueError("SVF requires an integration convention")
        if not source:
            raise ValueError("Motion implementation provenance is required")
        self.network, self.protocol = network, protocol
        self.source, self.field_kind = source, field_kind
        self.integration_steps, self.revision = integration_steps, revision

    def fields(self, short_fdk, spar, grid):
        packed = self.protocol.pack(short_fdk, spar, grid)
        output_grid = self.protocol.model_grid or grid
        output = self.network(packed)
        if output.shape != (1, WINDOW_COUNT, 3, *output_grid.shape) or not bool(torch.isfinite(output).all()):
            raise ValueError("Motion network must return finite [1,12,3,Z,Y,X] fields on the declared grid")
        values = output[0].float() if output.dtype in (torch.float16, torch.bfloat16) else output[0]
        velocity = None
        if self.field_kind == "svf_xyz_voxels":
            velocity = values
            values = integrate_voxel_displacement(values, self.integration_steps)
        convert = PullField if self.field_kind == "pull_zyx_mm" else PullField.from_voxel_xyz
        return tuple(convert(item, output_grid) for item in values), velocity


def independent_mpnet(options, protocol):
    """Reuse the separate local implementation with independent-model weights only."""
    module = importlib.import_module("marvel.models.mpnet")
    config = importlib.import_module("marvel.config").ModelConfig(**options)
    if config.k != WINDOW_COUNT:
        raise ValueError("Independent MP-Net must use twelve windows")
    network = module.MPNet(config)
    network.configure_stage(2)
    return MotionAdapter(network, protocol, "independent_marvel", field_kind="svf_xyz_voxels",
                         integration_steps=7)


@torch.no_grad()
def verify_fixture(adapter, path):
    """Match author-sample packed input and pull fields exported from the original run."""
    from .host import sha256

    if not adapter.revision or adapter.source == "independent_marvel":
        raise ValueError("Comparable author evidence requires a versioned author adapter")
    device = next(adapter.parameters()).device
    adapter.eval()
    with np.load(path, allow_pickle=False) as data:
        source = Grid(data["short_fdk"].shape, data["source_affine_zyx"])
        expected_grid = Grid(data["fields_zyx_mm"].shape[-3:], data["field_affine_zyx"])
        if expected_grid != (adapter.protocol.model_grid or source):
            raise ValueError("Official comparison uses a different field grid")
        short = torch.as_tensor(data["short_fdk"], dtype=torch.float32, device=device)
        spar = torch.as_tensor(data["spar"], dtype=torch.float32, device=device)
        packed = adapter.protocol.pack(short, spar, source)
        fields, _ = adapter.fields(short, spar, source)
        actual = torch.stack([field.displacement_mm for field in fields])
        comparisons = {"packed_input": packed, "fields_zyx_mm": actual}
        errors = {}
        for key, observed in comparisons.items():
            expected = torch.as_tensor(data[key], dtype=observed.dtype, device=device)
            torch.testing.assert_close(observed, expected, rtol=1e-4, atol=1e-5)
            errors[key] = float((observed - expected).abs().max())
    return {"source": adapter.source, "revision": adapter.revision,
            "sample_sha256": sha256(path), "maximum_absolute_error": errors}
