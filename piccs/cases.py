"""Case manifests, global view IDs and immutable measurement domains."""
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np
import tifffile

from .io import fingerprint, save_csv, save_json


def grid(shape, spacing, origin):
    return dict(shape=list(shape), spacing_mm=list(spacing), off_origin_mm=list(origin),
                axes="ZYX", direction=np.eye(3, dtype=int).tolist())


def read_mapping(path, n_views, phases, key):
    rows = {}
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not {"projection_index", "phase_label"}.issubset(reader.fieldnames or []):
            raise ValueError(f"{key}: mapping requires projection_index and phase_label")
        for rec in reader:
            i, p = int(rec["projection_index"]), int(rec["phase_label"])
            if not 0 <= i < n_views or i in rows:
                raise ValueError(f"{key}: duplicate or out-of-range view ID {i}")
            if p not in phases:
                raise ValueError(f"{key}: unknown phase {p} on view {i}")
            row = dict(view_id=i, phase=p)
            for col, cast in (("angle_deg", float), ("cycle", int), ("branch", str),
                              ("phase_fraction", float), ("time_s", float)):
                if rec.get(col):
                    row[col] = cast(rec[col])
                    if isinstance(row[col], float) and not np.isfinite(row[col]):
                        raise ValueError(f"{key}: nonfinite {col} on view {i}")
            rows[i] = row
    missing = sorted(set(range(n_views)) - rows.keys())
    if missing:
        raise ValueError(f"{key}: missing view IDs {missing[:10]}")
    empty = set(phases) - {r["phase"] for r in rows.values()}
    if empty:
        raise ValueError(f"{key}: empty phases {sorted(empty)}")
    return [rows[i] for i in range(n_views)]


def groups(rows, ids=None):
    selected = None if ids is None else set(ids)
    result = defaultdict(list)
    for row in sorted(rows, key=lambda r: r["view_id"]):
        i, p = row["view_id"], row["phase"]
        if p is not None and (selected is None or i in selected):
            result[p].append(i)
    return dict(sorted(result.items()))


def split_views(rows, protocol):
    if protocol not in {"all", "every5"}:
        raise ValueError(f"unknown view protocol {protocol}")
    by_phase = groups(rows)
    eligible = sorted(i for seq in by_phase.values() for i in seq)
    heldout = sorted(i for seq in by_phase.values() for i in seq[4::5]) if protocol == "every5" else []
    return sorted(set(eligible) - set(heldout)), heldout


def checked_ids(case, ids):
    seq = list(ids)
    if any(not isinstance(i, (int, np.integer)) for i in seq):
        raise ValueError(f"{case['key']}: view IDs must be integers")
    result = np.asarray(seq, dtype=np.intp)
    if result.size and (result.min() < 0 or result.max() >= case["shape"][0]
                        or len(set(seq)) != len(seq)):
        raise ValueError(f"{case['key']}: duplicate/out-of-range view IDs")
    return result


def open_rays(case):
    p = case["measurement"]
    if case["domain"] == "line_integral":
        raw = np.load(p, mmap_mode="r", allow_pickle=False)
        expected = np.float32
    elif case["domain"] == "raw_uint16":
        raw = tifffile.memmap(p, mode="r")
        expected = np.uint16
    else:
        raise ValueError(f"{case['key']}: unknown measurement domain")
    if raw.shape != tuple(case["shape"]) or raw.dtype.newbyteorder('=') != expected:
        raise ValueError(f"{case['key']}: measurement header changed")
    return raw


def fit_intensity(case, fit_ids):
    ids = checked_ids(case, fit_ids)
    if not len(ids):
        raise ValueError(f"{case['key']}: no fitting views")
    if case["domain"] == "line_integral":
        return dict(domain="line_integral")
    raw = open_rays(case)
    return dict(domain="raw_uint16", minimum=min(int(raw[i].min()) for i in ids),
                floor=10.0, scale=65535.0)


def read_lines(case, ids, intensity_state):
    raw = open_rays(case)
    lines = np.asarray(raw[checked_ids(case, ids)], dtype=np.float32, order="C")
    if case["domain"] == "raw_uint16":
        lines -= intensity_state["minimum"]
        lines += intensity_state["floor"]
        valid = lines > 0
        lines /= intensity_state["scale"]
        np.log(lines, out=lines, where=valid)
        np.negative(lines, out=lines, where=valid)
    else:
        valid = np.isfinite(lines)
    lines[~valid] = 0
    return lines, valid


def summarize_angles(case, ids):
    result = {}
    for phase, index in groups(case["rows"], ids).items():
        angles = np.sort([case["rows"][i]["angle_deg"] for i in index])
        gaps = np.diff(np.r_[angles, angles[0] + 360])
        result[str(phase)] = dict(count=len(index), angle_min_deg=float(angles[0]),
                                  angle_max_deg=float(angles[-1]),
                                  span_deg=float(angles[-1] - angles[0]),
                                  max_angular_gap_deg=float(gaps.max()))
    return result


def declare_case(kind, data_root, *, mapping=None, ecg=None):
    root = Path(data_root).resolve()
    if kind == "real":
        from .real import read_case
        case = read_case(root, mapping, ecg)
    elif kind == "sim-round5" and mapping is None and ecg is None:
        from .sim import read_case
        case = read_case(root)
    elif kind == "phantom" and mapping is None and ecg is None:
        from .phantom import read_case
        case = read_case(root)
    else:
        raise ValueError(f"unsupported case or mapping: {kind}")
    case["schema"] = 1
    case["data_root"] = str(root)
    paths = case.pop("provenance_paths")
    case["inputs"] = [fingerprint(case["measurement"], content=False),
                      *(fingerprint(p) for p in paths)]
    ids = [r["view_id"] for r in case["rows"]]
    if ids != list(range(case["shape"][0])):
        raise ValueError(f"{case['key']}: case rows must match all zero-based view IDs in order")
    case["protocols"] = {}
    for protocol in ("all", "every5"):
        fit, held = split_views(case["rows"], protocol)
        if set(groups(case["rows"], fit)) != set(case["phases"]):
            raise ValueError(f"{case['key']}: empty fitting phase in {protocol}")
        case["protocols"][protocol] = dict(fit_ids=fit, heldout_ids=held,
                                          fit_phase_stats=summarize_angles(case, fit),
                                          heldout_phase_stats=summarize_angles(case, held),
                                          allowed_stage_ids=dict(intensity_fit=fit, prior=fit, solver=fit,
                                                                 heldout_prediction=held, score=held))
    return case


def write_case(case, out_dir):
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    save_csv(out / "views.csv", case["rows"])
    path = out / "case.json"
    save_json(path, case)
    return path


def inspect_case(kind, data_root, out_dir, *, mapping=None, ecg=None):
    return write_case(declare_case(kind, data_root, mapping=mapping, ecg=ecg), out_dir)
