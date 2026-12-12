"""Generate a mixed Prior and phase-specific sparse FDK volumes from AHFP CT."""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

if __package__:
    from . import heart_grid as heart
    from .external_metal_crop import apply_external_metal_crop, crop_signature
else:
    import heart_grid as heart
    from external_metal_crop import apply_external_metal_crop, crop_signature

from generate_pig_first_phase_prior import (
    calibrate_attenuation,
    reconstruct_prior,
)
from series_calibration import (apply_reconstruction_calibration,
                                load_series_calibration, validate_calibration_round)
from moni.phase_mapping import build_projection_phase_mapping
from utils.tool import MedicalImageTool, TigreTool
import prior_noise as pg


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ROUND_ROOT = REPO_ROOT / "data" / "pig" / "AHFP-Round-1"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "outputs" / "round1_contrast_recon"
DEFAULT_SETTINGS_CSV = REPO_ROOT / "data" / "round1_contrast_recon_settings.csv"
PHASE_NAME = re.compile(r"IM(\d+)_ct\.nii\.gz", re.IGNORECASE)
OUTPUT_SUFFIXES = {
    "tif": (".tif",),
    "nii": (".nii.gz",),
    "both": (".tif", ".nii.gz"),
}

# Geometry and acquisition settings from the notebook's dynamic prior section.
N_PROJECTIONS = 600
ANGLE_SPAN_DEG = 300.0
VOXEL_SPACING_MULTIPLIER = 1.5
N_DETECTOR = (474, 648)
D_DETECTOR_MM = (0.616, 0.616)
DSO_MM = 750.0
DSD_MM = 1250.0
MIN_PHASE = 1
MAX_PHASE = 11
SOURCE_PADDING_HU = -2048.0
INTENSITY_PROCESSING = "hu_to_mu_valid_source_only_v1"
POST_CALIBRATION_PROCESSING = "polynomial_post_fdk_zero_preserved_v1"
PROJECTION_TYPE = "interpolated"
FDK_FILTER = "hann"


@dataclass(frozen=True)
class SeriesSettings:
    """Per-series acquisition and FOV settings from the CSV file."""

    shift_up_voxels: int = 0
    shift_down_voxels: int = 0
    shift_left_voxels: int = 0
    shift_right_voxels: int = 0
    voxel_spacing_multiplier: float = VOXEL_SPACING_MULTIPLIER
    n_detector_rows: int = N_DETECTOR[0]
    n_detector_cols: int = N_DETECTOR[1]
    d_detector_row_mm: float = D_DETECTOR_MM[0]
    d_detector_col_mm: float = D_DETECTOR_MM[1]
    dso_mm: float = DSO_MM
    dsd_mm: float = DSD_MM
    n_projections: int = N_PROJECTIONS
    angle_span_deg: float = ANGLE_SPAN_DEG
    min_phase: int = MIN_PHASE
    max_phase: int = MAX_PHASE
    padding_row_pixels: int = 100
    padding_col_pixels: int = 100
    fov_output_pixels: int = 256
    # Transverse FOV width in source voxels. Zero retains the legacy crop.
    fov_source_pixels: int = 0
    fov_mask_shrink_pixels: int = 10
    external_metal_crop_csv: str = ""
    heart_grid: heart.HeartGrid | None = None

    @property
    def n_detector(self) -> tuple[int, int]:
        return self.n_detector_rows, self.n_detector_cols

    @property
    def d_detector_mm(self) -> tuple[float, float]:
        return self.d_detector_row_mm, self.d_detector_col_mm

    def validate(self) -> None:
        for name in ("shift_up_voxels", "shift_down_voxels", "shift_left_voxels",
                     "shift_right_voxels", "padding_row_pixels", "padding_col_pixels",
                     "fov_mask_shrink_pixels", "fov_source_pixels"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative")
        for name in ("n_detector_rows", "n_detector_cols", "n_projections", "fov_output_pixels"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        for name in ("voxel_spacing_multiplier", "d_detector_row_mm", "d_detector_col_mm",
                     "dso_mm", "dsd_mm", "angle_span_deg"):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.padding_row_pixels > self.n_detector_rows or self.padding_col_pixels > self.n_detector_cols:
            raise ValueError("Projection padding cannot exceed detector size")


def load_series_settings(csv_path: Path) -> dict[str, SeriesSettings]:
    """Read one row per series, using zero translation for empty shift cells."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Series settings CSV not found: {csv_path}")
    defaults = asdict(SeriesSettings())
    defaults.pop("heart_grid")
    table = re.fullmatch(r"(round\d+)_heart_gt_settings\.csv", csv_path.name, re.I)
    geometry = heart.read_grids(csv_path.with_name(table[1] + "_heart_calibration.csv")) if table else None
    int_fields = {name for name, value in defaults.items() if isinstance(value, int)}
    result: dict[str, SeriesSettings] = {}
    with csv_path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        # Older settings CSVs omit the optional wide-FOV column.
        required = {"series", *(set(defaults) - {"fov_source_pixels", "external_metal_crop_csv"})}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"Settings CSV must contain columns: {sorted(required)}")
        for row in reader:
            name = (row["series"] or "").strip().replace("\\", "/").strip("/")
            if not name:
                raise ValueError("Settings CSV contains an empty series name")
            if name in result:
                raise ValueError(f"Duplicate settings for series: {name}")
            values = {
                key: (int(row[key]) if key in int_fields else float(row[key]))
                if row.get(key) is not None and row[key].strip() else default
                for key, default in defaults.items() if key != "external_metal_crop_csv"
            }
            crop_csv = (row.get("external_metal_crop_csv") or "").strip()
            if crop_csv:
                values["external_metal_crop_csv"] = str((csv_path.parent / crop_csv).resolve(strict=True))
            if geometry is not None:
                if name not in geometry:
                    raise ValueError(f"Missing heart geometry for {name} in {csv_path}")
                values["heart_grid"] = geometry[name]
            settings = SeriesSettings(**values)
            settings.validate()
            result[name] = settings
    return result


def configured_series(series, root, settings):
    """Apply the ten-phase policy only for versioned heart calibration tables."""
    result = []
    for directory, paths in series:
        relative = directory.relative_to(root).as_posix()
        if relative not in settings:
            raise ValueError(f"Settings CSV is missing series: {relative}")
        result.append((directory, heart.valid_phases(paths) if settings[relative].heart_grid else paths))
    return result


def select_series(
    series: list[tuple[Path, dict[int, Path]]], round_root: Path, selectors: list[str] | None
) -> list[tuple[Path, dict[int, Path]]]:
    """Filter by pig ID or relative series path, rejecting unknown names."""
    if not selectors:
        return series
    names = [part.strip().replace("\\", "/").strip("/")
             for value in selectors for part in value.split(",") if part.strip()]
    selected: set[Path] = set()
    for name in names:
        matches = [directory for directory, _ in series
                   if name in (directory.parent.name, directory.relative_to(round_root).as_posix())]
        if not matches:
            raise ValueError(f"Unknown series: {name}")
        selected.update(matches)
    return [(directory, paths) for directory, paths in series if directory in selected]


def discover_series(round_root: Path) -> list[tuple[Path, dict[int, Path]]]:
    """Find every contrast-enhanced CT series, excluding masks and controls."""
    if not round_root.is_dir():
        raise FileNotFoundError(f"Round 1 directory does not exist: {round_root}")
    grouped: dict[Path, dict[int, Path]] = {}
    for path in round_root.rglob("*_ct.nii.gz"):
        if not any("with_contrast" in part.lower() for part in path.relative_to(round_root).parts[:-1]):
            continue
        match = PHASE_NAME.fullmatch(path.name)
        if match is None:
            raise ValueError(f"Unexpected CT phase filename: {path}")
        phase = int(match.group(1))
        phases = grouped.setdefault(path.parent, {})
        if phase in phases:
            raise ValueError(f"Duplicate phase {phase} in {path.parent}")
        phases[phase] = path
    return [(directory, dict(sorted(phases.items()))) for directory, phases in sorted(grouped.items())]


def phase_indices(
    cycle_csv: Path, labels: tuple[int, ...], *, n_projections: int = N_PROJECTIONS,
    angle_span_deg: float = ANGLE_SPAN_DEG, min_phase: int = MIN_PHASE,
    max_phase: int = MAX_PHASE,
) -> dict[int, np.ndarray]:
    """Map all view indices to the available phase labels using cycle.csv."""
    for required in (min_phase, max_phase):
        if required not in labels:
            raise ValueError(f"Missing phase {required}; available phases: {labels}")
    mapping = build_projection_phase_mapping(
        cycle_csv,
        n_phases=len(labels),
        min_phase=min_phase,
        max_phase=max_phase,
        phase_labels=labels,
        start_index=0,
        n_projections=n_projections,
        angle_span_deg=angle_span_deg,
    )
    if [row.projection_index for row in mapping] != list(range(n_projections)):
        raise ValueError("Cycle mapping must cover every projection exactly once")
    result = {
        phase: np.asarray(
            [row.projection_index for row in mapping if row.phase_label == phase],
            dtype=np.int64,
        )
        for phase in labels
    }
    empty = [phase for phase, indices in result.items() if len(indices) == 0]
    if empty:
        raise ValueError(f"No projections mapped to phases: {empty}")
    return result


def calibrated_volume(
    hu: np.ndarray, polynomial: np.poly1d, air_threshold: float, air_value: float,
    *, apply_air_threshold: bool = True,
) -> np.ndarray:
    """Calibrate measured CT voxels only; leave source padding at zero."""
    result = np.empty(hu.shape, dtype=np.float32)
    for start in range(0, hu.shape[0], 16):
        end = min(start + 16, hu.shape[0])
        source = np.asarray(hu[start:end], dtype=np.float32)
        valid = source != SOURCE_PADDING_HU
        destination = result[start:end]
        destination.fill(0.0)
        if not np.any(valid):
            continue
        volume_mu = TigreTool.hu_to_mu(source[valid])
        if apply_air_threshold:
            destination[valid] = calibrate_attenuation(
                volume_mu, polynomial, air_threshold, air_value
            )
        else:
            destination[valid] = polynomial(np.asarray(volume_mu, dtype=np.float64))
    return result


def output_paths(
    output_dir: Path, labels: tuple[int, ...], output_format: str = "both",
) -> list[Path]:
    stems = ["prior_image"] + [f"phase_{phase:02d}_reconstruction" for phase in labels]
    return [output_dir / f"{stem}{suffix}" for stem in stems
            for suffix in OUTPUT_SUFFIXES[output_format]]


def settings_signature(settings: SeriesSettings) -> dict[str, Any]:
    """Keep disabled wide-FOV settings compatible with existing sidecars."""
    values = asdict(settings)
    if settings.heart_grid is None:
        values.pop("heart_grid")
    else:
        values["heart_grid"]["center"] = list(settings.heart_grid.center)
        values["heart_grid"]["spatial_metadata"] = heart.spatial_metadata()
        values["heart_grid"]["projection_spacing_zyx_mm"] = list(heart.PROJECTION_PITCH)
    crop_csv = values.pop("external_metal_crop_csv")
    if crop_csv:
        values["external_metal_crop_csv"] = crop_signature(crop_csv)
    if settings.fov_source_pixels == 0:
        values.pop("fov_source_pixels")
    return values


def configuration_signature(
    settings: SeriesSettings, cycle_csv: Path, calibration_csv: Path | None,
    output_format: str = "both",
    calibration_sha256: str | None = None,
    noise: pg.PriorNoise | None = None,
) -> dict[str, Any]:
    """Record the settings and source CSV contents that produced the images."""
    def source(path: Path) -> dict[str, str | None]:
        return {
            "path": str(path.resolve()),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None,
        }

    config = settings_signature(settings)
    extra = {}
    if noise is not None:
        extra["prior_noise"] = noise.signature
        if noise.profile == "native":
            config["heart_grid"] = dict(profile="native", scale=noise.scale, center=list(noise.center),
                                        spatial_metadata=heart.spatial_metadata(noise.spacing))
            config["max_phase"] = noise.phases
        elif "contrast" not in noise.signature:
            extra["phase_fdk_filter"] = FDK_FILTER
    return {
        **extra,
        "settings": config,
        "output_format": output_format,
        "projection_type": PROJECTION_TYPE,
        "fdk_filter": "ram_lak" if noise else FDK_FILTER,
        "intensity_processing": (POST_CALIBRATION_PROCESSING if calibration_csv is not None
                                 else INTENSITY_PROCESSING),
        "invalid_source_hu": SOURCE_PADDING_HU,
        "invalid_attenuation_value": 0.0,
        "cycle_csv": source(cycle_csv),
        "calibration_csv": (
            {**source(calibration_csv), **({"sha256": calibration_sha256} if calibration_sha256 else {})}
            if calibration_csv is not None else None
        ),
    }


def outputs_current(
    output_dir: Path, labels: tuple[int, ...], signature: dict[str, Any]
) -> bool:
    """Skip a series only when all images and their settings match."""
    fmt = signature.get("output_format", "both")
    noise = signature.get("prior_noise")
    prior_only = noise and (noise["profile"] == "native" or "contrast" in noise)
    paths = output_paths(output_dir, () if prior_only else labels, fmt)
    if noise:
        paths.extend(output_dir / ("prior_image_clean" + suffix) for suffix in OUTPUT_SUFFIXES[fmt])
    if noise and "contrast" in noise:
        from prior_contrast import COMPONENTS
        paths.extend(output_dir / (stem + suffix) for stem in COMPONENTS for suffix in OUTPUT_SUFFIXES[fmt])
    if not all(path.is_file() and path.stat().st_size > 0 for path in paths):
        return False
    sidecar = output_dir / "reconstruction_config.json"
    if not sidecar.is_file():
        return False
    try:
        saved = json.loads(sidecar.read_text(encoding="utf-8"))
        if not isinstance(saved, dict):
            return False
        if noise and not saved.pop("prior_noise_result", None):
            return False
        return saved == signature
    except (OSError, ValueError):
        return False


def save_image(image: np.ndarray, output_dir: Path, stem: str, spacing: tuple[float, ...]) -> None:
    MedicalImageTool.save(image, output_dir / f"{stem}.tif")
    MedicalImageTool.save(image, output_dir / f"{stem}.nii.gz", voxel_spacing=spacing)


def save_selected_image(
    image: np.ndarray, output_dir: Path, stem: str,
    spacing: tuple[float, ...], output_format: str,
) -> None:
    if output_format == "both":
        save_image(image, output_dir, stem, spacing)
    elif output_format == "tif":
        MedicalImageTool.save(image, output_dir / f"{stem}.tif")
    elif output_format == "nii":
        MedicalImageTool.save(image, output_dir / f"{stem}.nii.gz", voxel_spacing=spacing)
    else:
        raise ValueError(f"Unknown output format: {output_format}")


def process_series(
    series_dir: Path,
    phase_paths: dict[int, Path],
    output_dir: Path,
    indices_by_phase: dict[int, np.ndarray],
    polynomial: np.poly1d,
    air_threshold: float,
    air_value: float,
    *,
    settings: SeriesSettings | None = None,
    output_format: str = "both",
    apply_calibration: bool = False,
    noise: pg.PriorNoise | None = None,
) -> dict[str, Any]:
    """Project phase CTs once, then FDK the full prior and each sparse phase."""
    settings = SeriesSettings() if settings is None else settings
    settings.validate()
    if output_format not in OUTPUT_SUFFIXES:
        raise ValueError(f"Unknown output format: {output_format}")
    labels = tuple(phase_paths)
    if noise and (not apply_calibration or settings.heart_grid is None):
        raise ValueError("Prior noise requires calibrated heart settings")
    if settings.heart_grid is not None:
        native = noise is not None and noise.profile == "native"
        if noise:
            noise.check_mapping(indices_by_phase)
        if not native:
            phase_paths = heart.valid_phases(phase_paths)
        indices = np.concatenate([indices_by_phase[p] for p in phase_paths])
        if not np.array_equal(np.sort(indices), np.arange(settings.n_projections)):
            raise ValueError("Heart phase groups must cover each view exactly once")
        first = next(iter(phase_paths.values()))
        scan = pg.NativePriorScan(first, settings, noise) if native else heart.HeartScan(first, settings)
        if noise and "contrast" in noise.signature:
            if native:
                from prior_contrast import reconstruct as reconstruct_contrast
            else:
                from prior_h import reconstruct as reconstruct_contrast
            volumes, info = reconstruct_contrast(
                scan, series_dir, phase_paths, indices_by_phase, polynomial, noise)
            for stem, volume in volumes.items():
                heart.save_volume(volume, output_dir, stem, output_format, spacing=noise.spacing)
            print(f"  Prior contrast: {info['mode']} f={info['factor']:.6g}, "
                  f"streak SD={info['streak_sd']:.6g}, grain SD={info['grain_sd']:.6g}", flush=True)
            return dict(status="complete", projection_type=PROJECTION_TYPE, fdk_filter="ram_lak",
                        prior_noise_result=info, phase_view_counts={str(p): len(indices_by_phase[p]) for p in phase_paths},
                        phase_view_indices={str(p): indices_by_phase[p].tolist() for p in phase_paths},
                        prior_shape_zyx=list(heart.SHAPE), projection_off_origin_mm_zyx=(scan.origin if native else scan.geo.offOrigin).tolist(),
                        reconstruction_voxel_spacing_mm_zyx=list(noise.spacing),
                        grid=heart.spatial_metadata(noise.spacing))
        projections = np.empty((len(scan.angles), *settings.n_detector), np.float32)
        for phase, path in phase_paths.items():
            ix = indices_by_phase[phase]
            if native:
                projections[ix] = scan.project_views(path, ix)
            else:
                projections[ix], _ = scan.project(path, scan.angles[ix])
            print(f"  phase {phase:02d}: projected {len(ix)} views", flush=True)

        def reconstruct(views, angles, stem):
            image = scan.fdk(views, angles)
            if apply_calibration:
                image = apply_reconstruction_calibration(image, polynomial)
            heart.save_volume(image, output_dir, stem, output_format)

        details = {}
        spacing = noise.spacing if noise else (heart.PITCH,) * 3
        if noise:
            clean, noisy, result = pg.reconstruct(projections, scan, polynomial, noise, series_dir)
            heart.save_volume(clean, output_dir, "prior_image_clean", output_format, spacing=spacing)
            heart.save_volume(noisy, output_dir, "prior_image", output_format, spacing=spacing)
            del clean, noisy
            details["prior_noise_result"] = result
            print(f"  Prior {noise.profile}: f={noise.factor:.6g}, g={result['image_gain']:.6g} "
                  f"({result['image_gain_source']})", flush=True)
            if not native:
                details["phase_fdk_filter"] = FDK_FILTER
        else:
            reconstruct(projections, scan.angles, "prior_image")
        if not native:
            for phase in phase_paths:
                ix = indices_by_phase[phase]
                reconstruct(projections[ix], scan.angles[ix], f"phase_{phase:02d}_reconstruction")
        origin = scan.origin if native else scan.geo.offOrigin
        return dict(status="complete", projection_type=PROJECTION_TYPE, **details,
                    fdk_filter="ram_lak" if noise else FDK_FILTER,
                    phase_view_counts={str(p):len(indices_by_phase[p]) for p in phase_paths},
                    phase_view_indices={str(p):indices_by_phase[p].tolist() for p in phase_paths},
                    prior_shape_zyx=list(heart.SHAPE), projection_off_origin_mm_zyx=origin.tolist(),
                    reconstruction_voxel_spacing_mm_zyx=list(spacing), grid=heart.spatial_metadata(spacing))

    first_image = MedicalImageTool.read(phase_paths[labels[0]])
    volume_shape = tuple(first_image.data.shape)
    if len(volume_shape) != 3:
        raise ValueError(f"Expected 3-D CT volume: {phase_paths[labels[0]]}")
    spacing = tuple(float(v) for v in first_image.metadata["header"].get_zooms()[:3])
    del first_image

    tool = TigreTool()
    used_spacing = tuple(v * settings.voxel_spacing_multiplier for v in spacing)
    geometry = tool.set_geometry(
        volume_shape=volume_shape,
        voxel_spacing=used_spacing,
        n_detector=settings.n_detector,
        d_detector=settings.d_detector_mm,
        dso=settings.dso_mm,
        dsd=settings.dsd_mm,
    )
    # TIGRE offOrigin translates the input CT relative to the scanner. A
    # negative offset moves the sampled FOV down/right in source array axes.
    shift_down = settings.shift_down_voxels - settings.shift_up_voxels
    shift_right = settings.shift_right_voxels - settings.shift_left_voxels
    geometry.offOrigin = np.asarray(
        [0.0, -shift_down * used_spacing[1], -shift_right * used_spacing[2]],
        dtype=np.float32,
    )
    angles = tool.set_angles(0.0, settings.angle_span_deg, settings.n_projections)
    projections = np.empty((settings.n_projections, *settings.n_detector), dtype=np.float32)
    phase_view_counts: dict[str, int] = {}
    source_polynomial = np.poly1d([1.0, 0.0])

    for phase, path in phase_paths.items():
        image = MedicalImageTool.read(path)
        hu = np.asarray(image.data, dtype=np.float32)
        hu = apply_external_metal_crop(hu, path, settings.external_metal_crop_csv)
        image_spacing = tuple(float(v) for v in image.metadata["header"].get_zooms()[:3])
        if hu.shape != volume_shape or not np.allclose(image_spacing, spacing, rtol=0, atol=1e-5):
            raise ValueError(f"Phase shape or spacing differs from first phase: {path}")
        volume_mu = calibrated_volume(
            hu, source_polynomial, 0.0, 0.0, apply_air_threshold=False
        )
        selected = indices_by_phase[phase]
        phase_projections = TigreTool.project_tigre(
            volume_mu, geometry, angles[selected], projection_type=PROJECTION_TYPE,
        )
        expected_shape = (len(selected), *settings.n_detector)
        if phase_projections.shape != expected_shape:
            raise RuntimeError(f"Projection shape {phase_projections.shape} != {expected_shape}: {path}")
        projections[selected] = phase_projections
        phase_view_counts[str(phase)] = len(selected)
        print(f"  phase {phase:02d}: projected {len(selected)} views", flush=True)
        del image, hu, volume_mu, phase_projections
        gc.collect()

    output_dir.mkdir(parents=True, exist_ok=True)
    reconstruction_options = {
        "padding_row_pixels": settings.padding_row_pixels,
        "padding_col_pixels": settings.padding_col_pixels,
        "fov_output_transverse_pixels": settings.fov_output_pixels,
        "fov_source_pixels": settings.fov_source_pixels,
        "fov_mask_diameter_shrink_pixels": settings.fov_mask_shrink_pixels,
        "fdk_filter": FDK_FILTER,
    }
    prior, output_spacing = reconstruct_prior(
        projections, geometry, angles, tool, **reconstruction_options
    )
    if apply_calibration:
        prior = apply_reconstruction_calibration(prior, polynomial)
    save_selected_image(prior, output_dir, "prior_image", output_spacing, output_format)
    prior_shape = list(prior.shape)
    del prior
    gc.collect()

    phase_shapes: dict[str, list[int]] = {}
    for phase in labels:
        selected = indices_by_phase[phase]
        sparse, sparse_spacing = reconstruct_prior(
            projections[selected], geometry, angles[selected], tool,
            **reconstruction_options,
        )
        if apply_calibration:
            sparse = apply_reconstruction_calibration(sparse, polynomial)
        save_selected_image(sparse, output_dir, f"phase_{phase:02d}_reconstruction",
                            sparse_spacing, output_format)
        phase_shapes[str(phase)] = list(sparse.shape)
        print(f"  phase {phase:02d}: reconstructed {sparse.shape}", flush=True)
        del sparse
        gc.collect()

    return {
        "status": "complete",
        "projection_type": PROJECTION_TYPE,
        "fdk_filter": FDK_FILTER,
        "calibration_application": "post_fdk" if apply_calibration else "none",
        "output_format": output_format,
        "source_directory": str(series_dir),
        "phase_files": {str(phase): str(path) for phase, path in phase_paths.items()},
        "phase_view_counts": phase_view_counts,
        "volume_shape_zyx": list(volume_shape),
        "original_voxel_spacing_mm_zyx": list(spacing),
        "used_voxel_spacing_mm_zyx": list(used_spacing),
        "fov_shift_voxels_down_right": [shift_down, shift_right],
        "projection_off_origin_mm_zyx": geometry.offOrigin.tolist(),
        "settings": asdict(settings),
        "reconstruction_voxel_spacing_mm_zyx": list(output_spacing),
        "prior_shape_zyx": prior_shape,
        "phase_shapes_zyx": phase_shapes,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--cycle-csv", type=Path, required=True)
    calibration = parser.add_mutually_exclusive_group(required=True)
    calibration.add_argument("--calibration-csv", type=Path,
                             help="Per-round series table or legacy compare.csv; applied after FDK.")
    calibration.add_argument("--no-calibration", action="store_true",
                             help="Explicitly generate uncalibrated HU-to-mu reconstructions.")
    parser.add_argument("--settings-csv", type=Path, required=True)
    parser.add_argument("--output-format", choices=tuple(OUTPUT_SUFFIXES), default="tif",
                        help="Output file format (default: tif).")
    parser.add_argument(
        "--series", nargs="+", metavar="NAME",
        help="Only reconstruct these pig IDs or relative series paths (space or comma separated).",
    )
    parser.add_argument("--prior-noise", nargs="?", const="iso", choices=("iso", "native", "contrast", "h", "legacy-contrast"),
                        help="iso keeps clean sparse phases. native uses measured poses. "
                             "contrast or h uses the calibrated H-iso enhancement, streaks and NC_PG_1 "
                             "for the full Prior. legacy-contrast replays the native LV_WIDE_1 Prior.")
    parser.add_argument("--list", action="store_true", help="List input series and phase counts only.")
    parser.add_argument("--overwrite", action="store_true", help="Recompute complete output series.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    round_root = args.round_root.resolve()
    series = select_series(discover_series(round_root), round_root, args.series)
    if not series:
        raise FileNotFoundError(f"No contrast-enhanced CT series found under {round_root}")
    validate_calibration_round(args.settings_csv, round_root)
    settings_by_series = load_series_settings(args.settings_csv.resolve())
    missing_settings = [directory.relative_to(round_root).as_posix()
                        for directory, _ in series
                        if directory.relative_to(round_root).as_posix() not in settings_by_series]
    if missing_settings:
        raise ValueError(f"Settings CSV is missing series: {missing_settings}")
    calibration_path = args.calibration_csv.resolve(strict=True) if args.calibration_csv is not None else None
    validate_calibration_round(calibration_path, round_root)
    noise_by_dir = {}
    h_mode = args.prior_noise in ("contrast", "h")
    legacy = args.prior_noise == "legacy-contrast"
    profile = "iso" if h_mode else "native" if legacy else args.prior_noise
    if args.prior_noise:
        paired = args.settings_csv.resolve().name.replace("_heart_gt_settings.csv", "_heart_calibration.csv")
        if calibration_path != args.settings_csv.resolve().with_name(paired):
            raise ValueError("--prior-noise requires the matching roundN_heart_calibration.csv")
        for directory, paths in series:
            relative = directory.relative_to(round_root).as_posix()
            cfg = pg.load_noise(calibration_path, relative, profile,
                                settings_by_series[relative], directory, projection_only=legacy or h_mode)
            if h_mode:
                from prior_h import configure
                cfg = configure(cfg, calibration_path, relative, directory, settings_by_series[relative])
            elif legacy:
                from prior_contrast import configure
                cfg = configure(cfg, calibration_path, relative, directory)
            if profile == "native" and set(paths) != set(range(1, cfg.phases + 1)):
                raise ValueError(f"Unexpected native CT phases for {relative}")
            noise_by_dir[directory] = cfg
    if profile != "native":
        series = configured_series(series, round_root, settings_by_series)
    for directory, paths in series:
        relative = directory.relative_to(round_root).as_posix()
        settings = settings_by_series[relative]
        if settings.heart_grid:
            noise = noise_by_dir.get(directory)
            if noise:
                if h_mode:
                    spec = noise.signature["contrast"]
                    description = (f"{spec['model']} {spec['case']} beta={spec['beta']:.8g}, "
                                   f"alpha={spec['alpha']:.8g}, f={noise.factor:.8g}, g={noise.image_gain:.8g}, "
                                   f"status={spec['fields']['status']}")
                    if spec["fields"]["flags"]:
                        description += f" [{spec['fields']['flags']}]"
                elif legacy:
                    spec = noise.signature["contrast"]
                    description = (f"NC_PG_1 + {spec['model']} mode={spec['mode']} "
                                   f"time_scale={spec['controls']['time_scale']}, "
                                   f"gain={spec['parameters']['gain']}, f=auto, g=projection_only")
                    if spec["mode"] == "grain_only":
                        description = "NC_PG_1 mode=grain_only (LV disabled), f=auto, g=projection_only"
                else:
                    description = f"NC_PG_1 {noise.profile} f={noise.factor:.8g}, g={noise.image_gain}"
                print(f"{relative}: {noise.phases} phases, {noise.spacing} mm ZYX, {description}, Ram-Lak")
                if args.list:
                    noise.check_mapping(phase_indices(args.cycle_csv, tuple(paths), max_phase=noise.phases))
                continue
            print(f"{relative}: phases {tuple(paths)}, {heart.SHAPE} ZYX, {heart.PITCH} mm, s={settings.heart_grid.scale:.5f}")
            if args.list:
                phase_indices(args.cycle_csv, tuple(paths), n_projections=settings.n_projections,
                              angle_span_deg=settings.angle_span_deg, min_phase=settings.min_phase, max_phase=settings.max_phase)
            continue
        print(f"{relative}: {len(paths)} phases {tuple(paths)}, "
              f"FOV down/right = {settings.shift_down_voxels - settings.shift_up_voxels}/"
              f"{settings.shift_right_voxels - settings.shift_left_voxels} voxels")
    if args.list:
        return 0

    output_root = args.output_root.resolve()
    if h_mode or legacy:
        folder = "contrast_h_prior" if h_mode else "contrast_prior"
        output_root = output_root / folder / calibration_path.name.split("_")[0]
    elif profile == "native":
        output_root = output_root / "native_prior"
    output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = output_root / "manifest.json"
    manifest: dict[str, Any] = {
        "round_root": str(round_root),
        "cycle_csv": str(args.cycle_csv.resolve()),
        "settings_csv": str(args.settings_csv.resolve()),
        "attenuation_calibration": {"source_csv": str(calibration_path) if calibration_path else None,
                                    "mode": "requested" if calibration_path else "none"},
        "series": [],
    }
    failures = 0
    for directory, phase_paths in series:
        labels = tuple(phase_paths)
        destination = output_root / directory.relative_to(round_root)
        settings = settings_by_series[directory.relative_to(round_root).as_posix()]
        noise = noise_by_dir.get(directory)
        calibration_details = None
        try:
            relative = directory.relative_to(round_root).as_posix()
            if calibration_path is None:
                polynomial, air_threshold, air_value = np.poly1d([1.0, 0.0]), 0.0, 0.0
                calibration_details = {"calibration_scope": "none", "source_csv": None,
                                       "polynomial_coefficients": [1.0, 0.0]}
            else:
                polynomial, air_threshold, air_value, calibration_details = load_series_calibration(
                    calibration_path, relative
                )
            calibration_details["air_threshold_applied"] = False
            calibration_details["application"] = "post_fdk" if calibration_path else "none"
            signature = configuration_signature(
                settings, args.cycle_csv.resolve(), calibration_path,
                output_format=args.output_format,
                calibration_sha256=calibration_details.get("calibration_sha256"), noise=noise,
            )
            indices = phase_indices(
                args.cycle_csv.resolve(), labels,
                n_projections=settings.n_projections,
                angle_span_deg=settings.angle_span_deg,
                min_phase=settings.min_phase,
                max_phase=noise.phases if noise else settings.max_phase,
            )
            if not args.overwrite and outputs_current(destination, labels, signature):
                record: dict[str, Any] = {"status": "skipped_existing"}
                if noise:
                    saved = json.loads((destination / "reconstruction_config.json").read_text(encoding="utf-8"))
                    record["prior_noise_result"] = saved["prior_noise_result"]
            else:
                print(f"Processing {directory.relative_to(round_root)}", flush=True)
                (destination / "reconstruction_config.json").unlink(missing_ok=True)
                record = process_series(
                    directory, phase_paths, destination, indices,
                    polynomial, air_threshold, air_value, settings=settings,
                    output_format=args.output_format,
                    apply_calibration=calibration_path is not None, noise=noise,
                )
                if noise:
                    signature["prior_noise_result"] = record["prior_noise_result"]
                (destination / "reconstruction_config.json").write_text(
                    json.dumps(signature, ensure_ascii=False, indent=2), encoding="utf-8"
                )
        except Exception as exc:
            failures += 1
            record = {"status": "failed", "error_type": type(exc).__name__, "error": str(exc)}
            print(f"Failed {directory.relative_to(round_root)}: {exc}", flush=True)
        record["source_directory"] = str(directory)
        record["output_directory"] = str(destination)
        record["attenuation_calibration"] = calibration_details
        record["settings"] = signature["settings"] if noise and record["status"] != "failed" else asdict(settings)
        manifest["series"].append(record)
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        gc.collect()
    print(f"Finished {len(series)} series; {failures} failed. Manifest: {manifest_path}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
