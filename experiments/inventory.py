from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from rstar_marvel.case import ViewTable
from rstar_marvel.windows import ShortScan, TARGET_PHASES, select_windows


def legacy_inventory(root, seconds):
    root = Path(root)
    record = json.loads((root / "series_record.json").read_text(encoding="utf-8"))
    settings = record["settings"]
    with (root / "projection_phase_mapping.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    projections = np.load(root / "projections.npy", mmap_mode="r", allow_pickle=False)
    if projections.shape != (len(rows), settings["n_detector_rows"], settings["n_detector_cols"]):
        raise ValueError("The mapping and projection dimensions disagree")
    ids = [str(i) for i in range(len(rows))]
    if ids != [row["projection_index"] for row in rows]:
        raise ValueError("The mapping must be ordered by consecutive projection index")
    labels = np.array([int(row["phase_label"]) for row in rows])
    views = ViewTable(ids, np.linspace(0, seconds, len(rows)),
                      np.deg2rad([float(row["angle_deg"]) for row in rows]), labels,
                      time_source="assumed_uniform_10s_protocol" if seconds == 10 else "assumed_uniform_protocol")
    scan = ShortScan.centered_cone(settings["n_detector_cols"] * settings["d_detector_col_mm"], settings["dsd_mm"])
    windows = select_windows(views, scan, TARGET_PHASES)
    return {"origin": "simulated_from_discrete_ct", "projection_shape": list(projections.shape),
            "time_source": views.time_source, "duration_seconds": seconds, "short_scan": asdict(scan),
            "phase_counts": {str(label): int(count) for label, count in zip(*np.unique(labels, return_counts=True))},
            "windows": [asdict(window) for window in windows],
            "formal_ten_phase_protocol_verified": False}


def main():
    parser = argparse.ArgumentParser(description="Inventory the local legacy pig-heart simulation")
    parser.add_argument("series_directory")
    parser.add_argument("--duration-seconds", type=float, required=True)
    parser.add_argument("--output", required=True)
    options = parser.parse_args()
    report = legacy_inventory(options.series_directory, options.duration_seconds)
    Path(options.output).write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
