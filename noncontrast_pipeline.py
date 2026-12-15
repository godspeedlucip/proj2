"""Shared CLI and output handling for the four noncontrast entry points."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re

import numpy as np

if __package__:
    from . import heart_grid as heart, noncontrast_scan as nc
else:
    import heart_grid as heart
    import noncontrast_scan as nc

HERE = Path(__file__).resolve().parent
SETTINGS = HERE / "settings" / "noncontrast_local"
if not SETTINGS.is_dir():
    SETTINGS = HERE / "settings" / "heart_only"
PAIRS = SETTINGS / "noncontrast_pairs.json"
SUFFIXES = {"tif": (".tif",), "nii": (".nii.gz",), "both": (".tif", ".nii.gz")}
CONFIG = {"recon": "reconstruction_config.json", "gt": "gt_config.json",
          "direct": "gt_config.json", "mask": "mask_config.json"}


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    result = {r["series"].replace("\\", "/").strip("/"): r for r in rows}
    if len(result) != len(rows):
        raise ValueError(f"Duplicate series in {path}")
    return result


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.part")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def selected_pairs(root, number, selectors):
    pairs = json.loads(PAIRS.read_text(encoding="utf8"))
    by_name = {q["series"]: q for q in pairs if q["round_no"] == number}
    dirs = {d.relative_to(root).as_posix() for d in root.rglob("Heart_without_contrast_*") if d.is_dir()}
    chosen = set()
    for part in selectors or ():
        for key in part.replace("\\", "/").split(","):
            key = key.strip().strip("/")
            found = {d for d in dirs if key in (d, Path(d).parent.name)}
            if not found:
                raise ValueError(f"No matching Without series for {key!r} in {root}")
            chosen.update(found)
    names = chosen if selectors else dirs
    if not names:
        raise FileNotFoundError(f"No noncontrast scans in {root}")
    unknown = names - by_name.keys()
    if unknown:
        raise ValueError(f"Missing verified registration for {sorted(unknown)}")
    return [by_name[k] for k in sorted(names)]


def load_job(args, pair, grids, calibration, settings):
    name, ce = pair["series"], pair["paired"]
    folder = args.round_root/name
    if ce != name.replace("Heart_without_contrast_", "Heart_with_contrast_"):
        raise ValueError(f"Invalid With partner for {name}")
    text = (folder/"FinalTransformation.txt").read_text(encoding="utf-8-sig")
    params = [line.split(":", 1)[1] for line in text.splitlines() if line.startswith("Parameters:")]
    if len(params) != 1 or "FixedParameters: 0 0 0" not in text:
        raise ValueError(f"Invalid transformation file for {name}")
    np.testing.assert_allclose(np.fromstring(params[0], sep=" "), pair["txt_parameters"], atol=1e-6, rtol=0)
    grid = grids[ce]
    plan = nc.sampling(pair, grid)
    center = (np.array(pair["transform"]) @ np.r_[grid.center, 1])[:3]
    if name in grids:
        np.testing.assert_allclose(grids[name].center, center, rtol=0, atol=1e-5)
        if grids[name].scale != grid.scale:
            raise ValueError(f"With/Without scales differ for {name}")
    row = calibration.get(name, {})
    # Never use the With polynomial, contrast model or its native metal indices.
    poly = [0., 1., 0.]
    if not args.no_calibration and row and any(row.get(k) for k in ("poly_a2", "poly_a1", "poly_a0")):
        poly = [float(row[k]) for k in ("poly_a2", "poly_a1", "poly_a0")]
        if not np.isfinite(poly).all():
            raise ValueError("Non-finite NC intensity mapping")
    crop = None
    if row.get("external_metal_crop_csv"):
        candidate = (args.calibration_csv.parent/row["external_metal_crop_csv"]).resolve()
        if candidate.is_file():
            crop = candidate
    s = nc.acquisition(settings[name] if name in settings else settings[ce])
    groups = nc.phase_groups(s, args.cycle_csv)
    files = {}
    for k in heart.PHASES:
        if args.phase is not None and k != args.phase:
            continue
        path = folder/f"IM{k:05}_ct.nii.gz"
        nc.read_source(path, pair)
        if args.mode == "mask":
            path = folder/f"IM{k:05}_mask.nii.gz"
            if not path.is_file():
                continue
            nc.read_source(path, pair, mask=True)
        files[k] = path
    if args.phase and not files:
        raise FileNotFoundError(f"No annotated phase {args.phase} for {name}")
    common = dict(series=name, round=pair["round_no"], paired_series=ce, grid=heart.spatial_metadata(),
                  source_scale=grid.scale, with_center_zyx=list(grid.center), nc_center_zyx=center.tolist(),
                  with_to_nc=pair["transform"], output_to_nc=plan.output_nc.tolist(),
                  registration_method=pair["method"], review_phases=pair["review_phases"])
    return folder, plan, s, groups, files, poly, crop, common


def stems(kind, phases):
    if kind == "recon":
        return ["prior_image"] + [f"phase_{k:02}_reconstruction" for k in phases]
    if kind == "mask":
        return [f"phase_{k:02}_mask" for k in phases]
    return [f"phase_{k:02}_{key}" for k in phases for key in ("gt", "gt_valid_mask")]


def signature(kind, common, paths, fmt, scanner, groups, poly, crop):
    conf = dict(**common, kind=kind, output_format=fmt, version=1,
                inputs={str(k): [p.name, p.stat().st_size, p.stat().st_mtime_ns] for k, p in paths.items()})
    if kind == "mask":
        conf.update(interpolation="nearest")
    else:
        conf.update(polynomial=poly, unit="mm^-1", metal_crop="detect_on_native_nc" if crop is None else
                    dict(path=str(crop), sha256=hashlib.sha256(crop.read_bytes()).hexdigest()))
    if kind in ("recon", "gt"):
        conf.update(scanner=scanner, filter="hann", projection_type="interpolated", padding="symmetric",
                    projection_pitch_zyx_mm=list(heart.PROJECTION_PITCH))
    if kind == "recon":
        conf["phase_view_indices"] = {str(k): v.tolist() for k, v in groups.items()}
    return conf


def needs_run(dest, kind, conf, phases, overwrite):
    record = dest/CONFIG[kind]
    previous = json.loads(record.read_text(encoding="utf8")) if record.is_file() else {}
    if previous.get("kind", kind) != kind:
        raise ValueError("Direct and FDK GT use the same stems. Choose distinct output roots.")
    outputs = [f"{stem}{ext}" for stem in stems(kind, phases) for ext in SUFFIXES[conf["output_format"]]]
    if not overwrite and previous.get("signature") == conf and previous.get("complete"):
        saved = previous.get("files", {})
        if all((dest/p).is_file() and (dest/p).stat().st_size == saved.get(p) for p in outputs):
            return False
    if not overwrite and previous.get("signature") != conf and any((dest/p).exists() for p in outputs):
        raise FileExistsError(f"Different or untracked {kind} outputs in {dest}. Use a fresh root or --overwrite.")
    return True


def save(dest, stem, image, fmt, poly=None):
    if poly is not None and poly != [0., 1., 0.]:
        zero = image == 0
        image = np.polyval(poly, image).astype("f4")
        image[zero] = 0
    if not np.isfinite(image).all():
        raise ValueError(f"Non-finite {stem}")
    heart.save_volume(image, dest, stem + ".part", fmt)
    heart.check_partner(dest, stem + ".part")
    for suffix in SUFFIXES[fmt]:
        (dest/(stem+".part"+suffix)).replace(dest/(stem+suffix))


def verify_partner(root, name, stem, common):
    if root is None:
        return
    folder = root/name
    if not any((folder/(stem+suffix)).is_file() for suffix in SUFFIXES["both"]):
        raise FileNotFoundError(folder/stem)
    heart.check_partner(folder, stem)
    config = folder/CONFIG["gt" if stem.endswith("_gt") else "recon"]
    if config.exists():
        previous = json.loads(config.read_text(encoding="utf8"))
        if (not previous.get("complete")
                or any(previous["signature"].get(k) != common[k] for k in ("series", "round", "output_to_nc"))):
            raise ValueError(f"Partner is incomplete or has a different NC grid: {config}")


def process_series(args, pair, job):
    folder, plan, s, groups, files, poly, crop, common = job
    name = pair["series"]
    dest = args.output_root/name
    if pair["review_phases"] and not args.allow_review:
        raise ValueError(f"Review label agreement for phases {pair['review_phases']} before --allow-review")
    if not files:
        return "no_source_masks"
    for k in files:
        verify_partner(args.recon_root, name, f"phase_{k:02}_reconstruction", common)
        verify_partner(args.gt_root, name, f"phase_{k:02}_gt", common)
    kinds = [args.mode, "gt"] if args.with_gt else [args.mode]
    fmt = args.output_format
    configs = {kind: signature(kind, common, files, fmt, s, groups, poly, crop) for kind in kinds}
    active = {kind for kind in kinds if needs_run(dest, kind, configs[kind], files, args.overwrite)}
    if not active:
        return "skipped_existing"
    for kind in active:
        write_json(dest/CONFIG[kind], dict(kind=kind, signature=configs[kind], complete=False))
    if active.intersection({"recon", "gt"}):
        scan = nc.NoncontrastScan(s, plan)
    if "recon" in active:
        mix = np.empty((len(scan.angles), *scan.detector), "f4")
    stats = {}
    for k, path in files.items():
        prefix = f"phase_{k:02}"
        print(f"  {prefix}  {', '.join(sorted(active))}", flush=True)
        if "mask" in active:
            img = nc.read_source(path, pair, mask=True)
            data = np.asarray(img.dataobj)
            if data.min() < 0 or data.max() > 2:
                raise ValueError(f"Unexpected label range in {path}")
            label = nc.sample_roi(data, plan, labels=True)
            del data
            if not label.any():
                raise ValueError(f"No labelled heart in output for {path}")
            edges = [np.flatnonzero(label.any(axis=tuple({0,1,2}-{i}))) for i in range(3)]
            stats[str(k)] = dict(bbox_zyx=[[int(a[0]), int(a[-1]+1)] for a in edges],
                                 touches_edge=any(bool(a[0] == 0 or a[-1]+1 == n)
                                                  for a, n in zip(edges, heart.SHAPE)))
            save(dest, prefix+"_mask", label, fmt)
            continue
        hu = nc.read_hu(path, pair, crop)
        if "gt" in active or "direct" in active:
            valid = nc.validity(hu, plan, pair)
            stats[str(k)] = dict(valid_fraction=float(valid.mean()))
            save(dest, prefix+"_gt_valid_mask", valid.astype("u1"), fmt)
        if "direct" in active:
            gt = nc.to_mu(nc.sample_roi(hu, plan))
            del hu
        else:
            ix = groups[k]
            angles = scan.angles if "gt" in active else scan.angles[ix]
            expanded = nc.projection_input(hu, pair, plan, args.workers)
            del hu
            views = scan.project(expanded, angles)
            del expanded
            if "recon" in active:
                mix[ix] = views[ix] if "gt" in active else views
                save(dest, prefix+"_reconstruction", scan.fdk(mix[ix], scan.angles[ix]), fmt, poly)
            if "gt" in active:
                gt = scan.fdk(views, angles)
            del views
        if "gt" in active or "direct" in active:
            gt[~valid] = 0
            save(dest, prefix+"_gt", gt, fmt, poly)
            del gt, valid
    if "recon" in active:
        save(dest, "prior_image", scan.fdk(mix, scan.angles), fmt, poly)
    for kind in active:
        sizes = {stem+ext: (dest/(stem+ext)).stat().st_size
                 for stem in stems(kind, files) for ext in SUFFIXES[fmt]}
        write_json(dest/CONFIG[kind], dict(kind=kind, signature=configs[kind], complete=True,
                                         files=sizes, phase_checks=stats))
    return "complete"


def parse_args(mode, argv=None):
    parser = argparse.ArgumentParser(description=f"Generate registered noncontrast heart {mode} volumes.")
    parser.add_argument("--round-root", type=Path, required=True, help="AHFP-Round-N folder")
    parser.add_argument("--output-root", type=Path, help="Output root for this round")
    parser.add_argument("--settings-csv", type=Path, help="Defaults to roundN_heart_gt_settings.csv")
    parser.add_argument("--cycle-csv", type=Path, help="Defaults to cycle.csv in the settings directory")
    calibration = parser.add_mutually_exclusive_group()
    calibration.add_argument("--calibration-csv", type=Path, help="Heart grid and optional NC-only polynomial")
    calibration.add_argument("--no-calibration", action="store_true", help="Use physical mu and retain geometry")
    parser.add_argument("--series", nargs="+", help="Pig IDs or relative Heart_without_contrast paths")
    parser.add_argument("--output-format", choices=tuple(SUFFIXES), default="tif")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--list", action="store_true", help="Check inputs without writing or using CUDA")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--allow-review", action="store_true", help="Include cases flagged by label verification")
    parser.set_defaults(mode=mode, with_gt=False, gt_root=None, recon_root=None, phase=None)
    if mode == "recon":
        parser.add_argument("--with-gt", action="store_true", help="Also write 600-view GT and valid masks")
    else:
        parser.add_argument("--recon-root", type=Path, help="Optional NC reconstruction partner to verify")
    if mode == "mask":
        parser.add_argument("--gt-root", type=Path, help="Optional NC GT partner to verify")
        parser.add_argument("--phase", type=int, choices=heart.PHASES)
        parser.add_argument("--mask-resampling", choices=["nearest"], default="nearest")
    args = parser.parse_args(argv)
    if not args.list and not args.output_root:
        parser.error("--output-root is required unless --list is used")
    if args.workers < 1:
        parser.error("--workers must be positive")
    args.round_root = args.round_root.resolve()
    match = re.fullmatch(r"AHFP-Round-([1-6])", args.round_root.name, flags=re.I)
    if not match or not args.round_root.is_dir():
        parser.error("--round-root must point to AHFP-Round-1 through AHFP-Round-6")
    args.number = int(match[1])
    args.settings_csv = args.settings_csv or SETTINGS/f"round{args.number}_heart_gt_settings.csv"
    folder = args.settings_csv.resolve().parent
    args.calibration_csv = args.calibration_csv or folder/f"round{args.number}_heart_calibration.csv"
    args.cycle_csv = args.cycle_csv or folder/"cycle.csv"
    for path in (args.settings_csv, args.calibration_csv):
        m = re.search(r"round[-_]?(\d+)", path.name, re.I)
        if m and int(m[1]) != args.number:
            parser.error(f"Wrong round for {path}")
    if args.output_root is not None:
        args.output_root = args.output_root.resolve()
        if not args.list and (args.output_root == args.round_root or args.round_root in args.output_root.parents):
            parser.error("Choose an output directory outside the source round")
    return args


def run(mode, argv=None):
    args = parse_args(mode, argv)
    if not PAIRS.is_file():
        raise FileNotFoundError(
            f"Missing {PAIRS}. Extract get_data_noncontrast_local.zip at the repository root. "
            "See README_noncontrast.md."
        )
    settings, calibration = table(args.settings_csv), table(args.calibration_csv)
    grids = heart.read_grids(args.calibration_csv)
    pairs = selected_pairs(args.round_root, args.number, args.series)
    report = dict(mode=mode, round_root=str(args.round_root), settings_csv=str(args.settings_csv),
                  calibration_csv=str(args.calibration_csv), cycle_csv=str(args.cycle_csv), series=[])
    failures = 0
    for pair in pairs:
        name = pair["series"]
        try:
            job = load_job(args, pair, grids, calibration, settings)
            print(f"{name}  phases={list(job[4])}  scale={job[-1]['source_scale']:.8g}  "
                  f"review={pair['review_phases']}", flush=True)
            if args.list:
                continue
            status = process_series(args, pair, job)
            print(f"  {status}", flush=True)
            entry = dict(series=name, status=status, output_directory=str(args.output_root/name))
        except Exception as exc:
            failures += 1
            entry = dict(series=name, status="failed", error=str(exc))
            print(f"Failed {name}: {exc}", flush=True)
        if not args.list:
            report["series"].append(entry)
            write_json(args.output_root/f"noncontrast_{mode}_manifest.json", report)
    print(f"Noncontrast {mode}: {len(pairs)} series, {failures} failed.")
    return int(bool(failures))
