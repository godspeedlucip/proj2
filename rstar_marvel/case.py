from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Gate:
    seconds: float
    heartbeat: int | None = None

    def __post_init__(self):
        if not math.isfinite(self.seconds):
            raise ValueError("Gate time must be finite")


class ViewTable:
    """Acquisition-ordered IDs, elapsed seconds, and circular source angles in radians."""

    def __init__(self, ids, seconds, angles_rad, labels=None, *, time_source="timestamps"):
        self.ids = tuple(str(item) for item in ids)
        size = len(self.ids)
        self.seconds = np.array(seconds, dtype=float)
        angles = np.array(angles_rad, dtype=float)
        if size < 2 or any(not item.strip() for item in self.ids) or len(set(self.ids)) != size:
            raise ValueError("At least two unique, nonempty view IDs are required")
        if self.seconds.shape != (size,) or angles.shape != (size,):
            raise ValueError("View IDs, times and angles must have matching lengths")
        if not np.isfinite(self.seconds).all() or not np.isfinite(angles).all():
            raise ValueError("View times and angles must be finite")
        self.angles_rad = np.unwrap(angles)
        steps = np.diff(self.angles_rad)
        if np.any(np.diff(self.seconds) <= 0) or not (np.all(steps > 1e-9) or np.all(steps < -1e-9)):
            raise ValueError("Timestamps and unwrapped angles must progress without repeated views")
        self.labels = None if labels is None else np.array(labels)
        if self.labels is not None and (
            self.labels.shape != (size,) or not np.issubdtype(self.labels.dtype, np.integer)
        ):
            raise ValueError("Phase labels must be one integer per view")
        if not time_source:
            raise ValueError("Time provenance is required")
        self.time_source = time_source
        for array in (self.seconds, self.angles_rad, self.labels):
            if array is not None:
                array.setflags(write=False)

    @classmethod
    def from_uniform_rate(cls, ids, angles_rad, frames_per_second, labels=None):
        ids = tuple(ids)
        if not math.isfinite(frames_per_second) or frames_per_second <= 0:
            raise ValueError("A measured positive frame rate is required")
        return cls(ids, np.arange(len(ids)) / frames_per_second, angles_rad, labels,
                   time_source="documented_uniform_frame_rate")

    def __len__(self):
        return len(self.ids)


@dataclass(frozen=True)
class Acquisition:
    case_id: str
    animal_id: str
    origin: str
    projection_source: str
    views: ViewTable
    gates: dict[int, tuple[Gate, ...]] | None
    projections: np.ndarray
    metadata: dict

    @classmethod
    def load(cls, path):
        """Read manifest JSON and a memory-mapped projection array [N,V,U]."""
        path = Path(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        for key in ("case_id", "animal_id", "projection_source", "intensity_domain"):
            if not isinstance(data.get(key), str) or not data[key].strip():
                raise ValueError(f"Acquisition requires {key}")
        if data.get("origin") not in ("measured", "simulated"):
            raise ValueError("Acquisition origin must be measured or simulated")
        if not isinstance(data.get("geometry"), dict) or not data["geometry"]:
            raise ValueError("Calibrated geometry and reconstruction grid are required")
        view = data["views"]
        args = (view["ids"], view["angles_rad"])
        labels = view.get("labels")
        if "seconds" in view:
            if "frames_per_second" in view:
                raise ValueError("Specify one acquisition clock")
            views = ViewTable(args[0], view["seconds"], args[1], labels,
                              time_source=view.get("time_source", "timestamps"))
        else:
            views = ViewTable.from_uniform_rate(*args, view["frames_per_second"], labels)
        gates = None if "gates" not in data else {
            int(phase): tuple(Gate(**item) for item in events) for phase, events in data["gates"].items()
        }
        projections = np.load(path.parent / data["projections"], mmap_mode="r", allow_pickle=False)
        detector = data["geometry"].get("detector_shape_vu")
        if projections.ndim != 3 or len(projections) != len(views) or (
            detector is not None and tuple(detector) != projections.shape[1:]
        ):
            raise ValueError("Projection array must match the acquisition and detector")
        return cls(data["case_id"], data["animal_id"], data["origin"], data["projection_source"],
                   views, gates, projections, data)

    def inventory(self):
        labels = {} if self.views.labels is None else {
            str(label): int(count) for label, count in zip(*np.unique(self.views.labels, return_counts=True))
        }
        return {"case_id": self.case_id, "animal_id": self.animal_id, "origin": self.origin,
                "projection_source": self.projection_source, "projection_shape": list(self.projections.shape),
                "time_source": self.views.time_source, "duration_seconds": float(np.ptp(self.views.seconds)),
                "angle_span_degrees": float(np.rad2deg(np.ptp(self.views.angles_rad))),
                "phase_view_counts": labels, "gating": "events" if self.gates is not None else "labels",
                "geometry": self.metadata["geometry"], "calibration": self.metadata.get("calibration"),
                "target_ct": self.metadata.get("target_ct"), "intensity_domain": self.metadata["intensity_domain"]}
