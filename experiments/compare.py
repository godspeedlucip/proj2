from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from rstar_marvel.bridge import Grid
from rstar_marvel.cache import _json

from .evaluate import ProfileSpec, paired_animals, phase_metrics


def evaluate_manifest(manifest, output, protocol):
    path = Path(manifest)
    data = json.loads(path.read_text(encoding="utf-8"))
    settings = json.loads(Path(protocol).read_text(encoding="utf-8"))
    profile = ProfileSpec(**settings["profile"])
    report, traces, excluded = [], {}, []
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    for index, row in enumerate(data["rows"]):
        identity = {key: row[key] for key in ("animal_id", "scan_id", "phase", "group", "condition", "stage")}
        identity["motion_class"] = row.get("motion_class")
        if row.get("exclusion"):
            excluded.append({**identity, "reason": row["exclusion"]})
            continue
        grid = Grid(**row["grid"])
        arrays = (np.load(path.parent / row[key], allow_pickle=False)
                  for key in ("prediction", "target", "roi", "wall_points_mm", "normals"))
        prediction, target, roi, points, normals = arrays
        stats, evidence = phase_metrics(prediction, target, roi, grid, points, normals, profile)
        report.append({**identity, **stats})
        for key, values in zip(("distance_mm", "prediction", "reference", "measurable"), evidence):
            traces[f"row{index:05d}_{key}"] = values
        report[-1]["trace_id"] = f"row{index:05d}"
    comparisons = []
    for request in data["comparisons"]:
        rows = [row for row in report if all(row.get(key) == value for key, value in request["where"].items())]
        if len({row["stage"] for row in rows}) > 1:
            raise ValueError("Request one stage at a time")
        if "condition" in request:
            rows = [row for row in rows if row["condition"] == request["condition"]]
            rows = [{**row, "condition": row["group"], "group": "matched"} for row in rows]
        if request.get("compare_group_gains"):
            # Each gain is calculated relative to that group's static baseline.
            by_phase = {}
            for row in rows:
                key = (row["animal_id"], row["scan_id"], row["phase"], row["group"])
                current = by_phase.setdefault(key, {})
                if row["condition"] in current:
                    raise ValueError("Duplicate group gain input")
                current[row["condition"]] = row
            gains = []
            first, second = request.get("gain_conditions", ["static", "marvel"])
            for pair in by_phase.values():
                origin, dynamic = pair.get(first), pair.get(second)
                example = next(iter(pair.values()))
                a = None if origin is None else origin["wall_mae_mm"]
                b = None if dynamic is None else dynamic["wall_mae_mm"]
                gains.append({**example, "condition": example["group"], "group": "matched",
                              "wall_mae_mm": a - b if a is not None and b is not None else None})
            rows = gains
        stats = paired_animals(rows, request["conditions"], seed=settings["bootstrap_seed"],
                               draws=settings["bootstrap_draws"])
        comparisons.append({**request, **stats})
    _json(root / "comparison.json", {"metrics": report, "exclusions": excluded, "comparisons": comparisons})
    np.savez_compressed(root / "profiles.npz", **traces)


def main():
    parser = argparse.ArgumentParser(description="Evaluate phase-matched physical edge profiles")
    parser.add_argument("manifest")
    parser.add_argument("protocol")
    parser.add_argument("output")
    options = parser.parse_args()
    evaluate_manifest(options.manifest, options.output, options.protocol)


if __name__ == "__main__":
    main()
