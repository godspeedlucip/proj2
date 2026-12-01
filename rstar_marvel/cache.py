from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from .bridge import Grid
from .case import Acquisition
from .host import sha256
from .prepare import Calibration, ContributionPreparer
from .tigre_fdk import TigreFDK
from .windows import ShortScan, TARGET_PHASES, select_windows


def _phase_axis(phases):
    phases = tuple(phases)
    if len(phases) not in (10, 11) or any(type(p) is not int or p < 1 for p in phases) or tuple(sorted(set(phases))) != phases:
        raise ValueError("Expected the ten or eleven actual ordered phase labels")
    return phases


def prepare_case(manifest_path, output, *, audit=False):
    acquisition = Acquisition.load(manifest_path)
    spec = acquisition.metadata["geometry"]
    scan = ShortScan(**spec["short_scan"]) if "short_scan" in spec else ShortScan.centered_cone(
        spec["detector_shape_vu"][1] * spec["detector_spacing_vu_mm"][1], spec["dsd_mm"])
    phases = _phase_axis(acquisition.metadata.get("target_phases", TARGET_PHASES))
    windows = select_windows(acquisition.views, scan, phases, acquisition.gates)
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    inventory = {**acquisition.inventory(), "short_scan": asdict(scan), "windows": [asdict(w) for w in windows]}
    _json(root / "inventory.json", inventory)
    if any(window.status != "ok" for window in windows):
        raise ValueError("At least one phase has no complete short scan. See inventory.json")

    backend, grid = TigreFDK.from_manifest(spec)
    calibration = Calibration(**(acquisition.metadata.get("calibration") or {}))
    recon = ContributionPreparer(acquisition.projections, acquisition.views, grid, backend,
                                 acquisition.metadata["intensity_domain"])
    np.save(root / "full_fdk.npy", recon.full_fdk)
    sparse_path = acquisition.metadata.get("sparse_fdk")
    if sparse_path is not None:
        sparse = np.load(Path(manifest_path).parent / sparse_path, mmap_mode="r", allow_pickle=False)
    else:
        labels = acquisition.views.labels
        if labels is None or any(np.count_nonzero(labels == phase) < 2 for phase in phases):
            raise ValueError("Supply original calibrated sparse FDK or eligible sparse view labels for all actual phases")
        sparse = np.stack([calibration(backend.direct(acquisition.projections[labels == phase],
                                                     acquisition.views.angles_rad[labels == phase], short=False))
                           for phase in phases])
    if sparse.shape != (len(phases), *grid.shape) or not np.isfinite(sparse).all():
        raise ValueError("Sparse FDK must be a finite calibrated [T,Z,Y,X] tensor")
    np.save(root / "sparse_fdk.npy", np.asarray(sparse, dtype=np.float32))

    for window in windows:
        target = recon.prepare_target(window, audit=audit)
        directory = root / f"phase_{window.phase:02d}"
        directory.mkdir()
        for key in ("short_fdk", "short_contributions", "full_contributions"):
            np.save(directory / f"{key}.npy", getattr(target, key))
        data = target.metadata
        if audit:
            data["short_sum_error"] = asdict(target.short_error)
            data["full_sum_error"] = asdict(target.full_error)
            np.save(directory / "short_sum_error.npy", target.short_error_map)
            np.save(directory / "full_sum_error.npy", target.full_error_map)
        _json(directory / "metadata.json", data)
    _json(root / "cache.json", {"schema_version": 1, "case_id": acquisition.case_id,
                                "animal_id": acquisition.animal_id, "phases": phases,
                                "input_manifest_sha256": sha256(manifest_path), "grid": asdict(grid),
                                "calibration": asdict(calibration), "raw_intensity_domain": recon.intensity_domain,
                                "intensity_domain": acquisition.metadata.get("calibrated_intensity_domain",
                                                                             recon.intensity_domain)})


def _json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


class CachedCase:
    def __init__(self, root, *, cache_arrays=False):
        self.root = Path(root)
        self._resident = {} if cache_arrays else None
        self.metadata_path = self.root / "cache.json"
        self.metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        if self.metadata.get("schema_version") != 1:
            raise ValueError("Inference requires a versioned phase cache")
        self.phases = _phase_axis(self.metadata["phases"])
        self.grid = Grid(**self.metadata["grid"])
        self.calibration = Calibration(**self.metadata["calibration"])

    @property
    def full_fdk(self):
        return self._array("full_fdk.npy", self.grid.shape)

    @property
    def sparse_fdk(self):
        return self._array("sparse_fdk.npy", (len(self.phases), *self.grid.shape))

    def _array(self, path, shape):
        if self._resident is not None and path in self._resident:
            return self._resident[path]
        result = np.load(self.root / path, mmap_mode="c" if self._resident is None else None, allow_pickle=False)
        if result.shape != shape or result.dtype.kind != "f":
            raise ValueError(f"Cache array {path} does not match the expected shape or dtype")
        if self._resident is not None:
            self._resident[path] = result
        return result

    def target(self, phase):
        if phase not in self.phases:
            raise ValueError("Unexpected target phase")
        prefix = f"phase_{phase:02d}"
        return (
            self._array(f"{prefix}/short_fdk.npy", self.grid.shape),
            self._array(f"{prefix}/short_contributions.npy", (12, *self.grid.shape)),
            self._array(f"{prefix}/full_contributions.npy", (12, *self.grid.shape)),
        )
