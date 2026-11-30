from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .case import Gate, ViewTable

WINDOW_COUNT = 12
TARGET_PHASES = tuple(range(1, 11))


@dataclass(frozen=True)
class ShortScan:
    angle_span_rad: float
    protocol: str

    def __post_init__(self):
        if not math.pi <= self.angle_span_rad < 2 * math.pi or not self.protocol:
            raise ValueError("Provide the validated short-scan protocol and angular span in radians")

    @classmethod
    def centered_cone(cls, detector_width_mm, source_detector_mm):
        if not 0 < detector_width_mm or not 0 < source_detector_mm:
            raise ValueError("Detector width and source-to-detector distance must be positive")
        return cls(math.pi + 2 * math.atan(detector_width_mm / (2 * source_detector_mm)), "centered_cone")


@dataclass(frozen=True)
class Window:
    phase: int
    status: str
    indices: tuple[int, ...] = ()
    groups: tuple[tuple[int, ...], ...] = ()
    edges_seconds: tuple[float, ...] = ()
    target_seconds: float | None = None
    heartbeat: int | None = None
    time_source: str | None = None
    angle_span_rad: float | None = None
    center_error_seconds: float | None = None
    view_fraction: float = 0.
    source_view_ids: tuple[str, ...] = ()
    group_angle_spans_rad: tuple[float | None, ...] = ()
    time_clock: str | None = None

    @property
    def duration_seconds(self):
        return self.edges_seconds[-1] - self.edges_seconds[0] if self.edges_seconds else None


def _label_events(views, phase):
    if views.labels is None:
        return ()
    indices = np.flatnonzero(views.labels == phase)
    intervals = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
    return tuple(Gate(float(views.seconds[group[[0, -1]]].mean())) for group in intervals if len(group))


def select_windows(views: ViewTable, geometry: ShortScan, target_phases, gates=None):
    """Select contiguous views on either side of each gate, then bin by elapsed time."""
    phases = tuple(target_phases)
    if not phases or len(set(phases)) != len(phases):
        raise ValueError("Target phases must be nonempty and unique")
    times = views.seconds
    angles = np.abs(views.angles_rad - views.angles_rad[0])
    scan_midpoint = float(times[[0, -1]].mean())
    half_span = geometry.angle_span_rad / 2
    source = "gating_event" if gates is not None else "discrete_label_midpoint"
    selected = []
    for phase in phases:
        events = gates.get(phase, ()) if gates is not None else _label_events(views, phase)
        eligible = []
        for gate in sorted(events, key=lambda item: (abs(item.seconds - scan_midpoint), item.seconds)):
            center = np.interp(gate.seconds, times, angles)
            left = np.searchsorted(angles, center - half_span, side="right") - 1
            right = np.searchsorted(angles, center + half_span, side="left")
            if left < 0 or right >= len(times):
                continue
            edges = np.linspace(times[left], times[right], WINDOW_COUNT + 1)
            indices = np.arange(left, right + 1)
            bins = np.searchsorted(edges[1:-1], times[indices], side="right")
            groups = tuple(tuple(int(i) for i in indices[bins == k]) for k in range(WINDOW_COUNT))
            status = "ok" if all(groups) else "empty_subwindow"
            window = Window(
                phase, status, tuple(int(i) for i in indices), groups, tuple(float(t) for t in edges),
                gate.seconds, gate.heartbeat, source, float(angles[right] - angles[left]),
                float((times[left] + times[right]) / 2 - gate.seconds), len(indices) / len(views),
                tuple(views.ids[i] for i in indices),
                tuple(float(angles[g[-1]] - angles[g[0]]) if g else None for g in groups),
                views.time_source,
            )
            eligible.append(window)
            if status == "ok":
                break
        if eligible:
            selected.append(eligible[-1] if eligible[-1].status == "ok" else eligible[0])
        else:
            selected.append(Window(phase, "insufficient_angular_coverage" if events else "missing_phase",
                                   time_source=source, time_clock=views.time_source))
    return tuple(selected)
