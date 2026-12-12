"""Fixed heart ROI in scanner coordinates; all in-memory volume indices are Z,Y,X."""
from __future__ import annotations

import csv
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import affine_transform, zoom
import tifffile

if __package__:
    from .external_metal_crop import apply_external_metal_crop
    from .utils.tool import TigreTool
else:
    from external_metal_crop import apply_external_metal_crop
    from utils.tool import TigreTool

PROFILE = "heart_iso0456449_bbox_v1"
SHAPE = (256, 288, 288)
PITCH = 0.456449
PROJECTION_PITCH = (PITCH, PITCH / 2, PITCH / 2)
PHASES = tuple(range(1, 11))


def fit_boxes(boxes, native_pitch, real_size):
    """Half-open voxel boxes include the full support of the foreground voxels."""
    boxes = np.asarray(boxes, dtype=float)
    pitch = np.asarray(native_pitch, dtype=float)
    target = np.asarray(real_size, dtype=float)
    lengths = (boxes[:, :, 1] - boxes[:, :, 0]) * pitch
    if not np.isfinite(lengths).all() or np.any(lengths <= 0) or not np.all(target > 0):
        raise ValueError("Empty or invalid heart dimensions")
    native = np.median(lengths, axis=0)
    low, high = boxes[:, :, 0].min(0), boxes[:, :, 1].max(0)
    union = (high - low) * pitch
    fov = np.array(SHAPE) * PITCH
    desired = float(np.exp(np.log(target / native).mean()))
    scale = min(desired, float(np.min((fov - 10.) / union)))
    return dict(scale=scale, target_scale=desired, center=(low + high - 1) / 2,
                native=native, scaled=native * scale, margin=(fov - union * scale) / 2)


@dataclass(frozen=True)
class ProjectionSampling:
    shape: tuple
    stride: np.ndarray
    offset: np.ndarray
    off_origin: np.ndarray


@dataclass(frozen=True)
class HeartGrid:
    scale: float
    center: tuple
    profile: str = PROFILE

    def output_sampling(self, spacing):
        stride = PITCH / (self.scale * np.asarray(spacing))
        return stride, np.asarray(self.center) - (np.array(SHAPE) - 1) / 2 * stride

    def projection_sampling(self, shape, spacing):
        scaled_pitch = self.scale * np.asarray(spacing)
        native_mid = (np.array(shape) - 1) / 2
        iso_shape = np.ceil(np.array(shape) * scaled_pitch / PITCH).astype(int)
        stride = PITCH / scaled_pitch
        offset = native_mid - (iso_shape - 1) / 2 * stride
        return ProjectionSampling(tuple(iso_shape), stride, offset,
                                  (native_mid - self.center) * scaled_pitch)

    def sample(self, volume, spacing, order, dtype):
        stride, offset = self.output_sampling(spacing)
        return affine_transform(volume, np.diag(stride), offset, output_shape=SHAPE,
                                order=order, output=dtype, mode="constant", cval=0, prefilter=False)


def read_grids(path):
    result = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = row["series"].strip().replace("\\", "/")
            if key in result or row.get("geometry_profile") != PROFILE:
                raise ValueError(f"Duplicate series or unsupported heart geometry: {key} in {path}")
            shape = tuple(int(row[f"geometry_output_{a}"]) for a in "zyx")
            spacing = tuple(float(row[f"geometry_voxel_{a}_mm"]) for a in "zyx")
            center = tuple(float(row[f"geometry_center_{a}_index"]) for a in "zyx")
            scale = float(row["geometry_source_scale"])
            if (shape != SHAPE or spacing != (PITCH,) * 3 or scale <= 0
                    or not np.isfinite([*center, scale]).all()):
                raise ValueError(f"Invalid isotropic geometry for {key} in {path}")
            result[key] = HeartGrid(scale, center)
    return result


def valid_phases(paths):
    missing = set(PHASES) - paths.keys()
    if missing:
        raise ValueError(f"Missing required heart CT phases {sorted(missing)}")
    return {p: paths[p] for p in PHASES}


def source_image(path, reference=None):
    """AHFP stores its slice axis first, including in its diagonal NIfTI header."""
    image = nib.load(str(path))
    spacing = image.header.get_zooms()[:3]
    if len(image.shape) != 3 or not np.allclose(image.affine[:3,:3], np.diag(spacing), rtol=0, atol=1e-6):
        raise ValueError(f"Unexpected AHFP source orientation: {path}")
    if reference is not None and (image.shape != reference.shape or
            not np.allclose(image.affine, reference.affine, rtol=0, atol=1e-5)):
        raise ValueError(f"Source grid differs from first CT: {path}")
    return image


def projection_volume(mu, plan):
    iso = affine_transform(mu, np.diag(plan.stride), plan.offset, output_shape=plan.shape,
                           order=1, mode="grid-constant", output=np.float32, prefilter=False)
    expanded = np.empty((plan.shape[0], plan.shape[1]*2, plan.shape[2]*2), dtype=np.float32)

    def expand(z):
        slab = slice(z, min(z+12, plan.shape[0]))
        zoom(iso[slab], (1, 2, 2), order=1, grid_mode=True, mode="nearest",
             prefilter=False, output=expanded[slab])

    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(expand, range(0, len(iso), 12)))
    return expanded


def pad_detector(projections, rows, cols):
    return np.pad(projections, ((0, 0), (rows, rows), (cols, cols)), mode="symmetric")


def scanner_geometry(settings, shape, pitch, detector):
    return TigreTool.build_tigre_geometry(shape, pitch, n_detector=detector,
            d_detector=settings.d_detector_mm, dso=settings.dso_mm, dsd=settings.dsd_mm)


class HeartScan:
    def __init__(self, path, settings):
        self.settings = settings
        self.grid = settings.heart_grid
        self.reference = source_image(path)
        self.spacing = self.reference.header.get_zooms()[:3]
        if np.any(np.asarray(self.grid.center) < 0) or np.any(np.asarray(self.grid.center) >= self.reference.shape):
            raise ValueError(f"Heart center outside source: {path}")
        self.plan = self.grid.projection_sampling(self.reference.shape, self.spacing)
        self.angles = TigreTool.make_angles(settings.n_projections, 0, settings.angle_span_deg)
        self.geo = scanner_geometry(settings, np.array(self.plan.shape) * [1,2,2],
                                    PROJECTION_PITCH, settings.n_detector)
        self.geo.offOrigin = self.plan.off_origin.astype(np.float32)
        detector = np.array(settings.n_detector) + 2*np.array([settings.padding_row_pixels, settings.padding_col_pixels])
        self.roi = scanner_geometry(settings, SHAPE, (PITCH,) * 3, detector)

    def project(self, path, angles, *, with_validity=False):
        img = source_image(path, self.reference)
        hu = apply_external_metal_crop(np.asanyarray(img.dataobj), path, self.settings.external_metal_crop_csv)
        valid = validity_mask(hu, self.grid, self.spacing) if with_validity else None
        mu = TigreTool.hu_to_mu(hu)
        del hu
        expanded = projection_volume(mu, self.plan)
        del mu
        views = TigreTool.project_tigre(expanded, self.geo, angles, projection_type="interpolated")
        if views.shape != (len(angles), *self.settings.n_detector) or not np.isfinite(views).all():
            raise ValueError(f"Invalid forward projections from {path}")
        return views, valid

    def fdk(self, views, angles):
        padded = pad_detector(views, self.settings.padding_row_pixels, self.settings.padding_col_pixels)
        out = TigreTool.reconstruct_tigre(padded, self.roi, angles, fdk_filter="hann")
        if out.shape != SHAPE or not np.isfinite(out).all():
            raise ValueError("Invalid heart FDK output")
        return out


def validity_mask(hu, grid, spacing):
    weights = grid.sample((hu != -2048).astype(np.float32), spacing, 1, np.float32)
    return (weights >= 1 - 1e-6).astype(np.uint8)


def spatial_metadata(spacing=None):
    # Index coordinates are ZYX, scanner coordinates XYZ, with the isocenter at zero.
    spacing = np.array((PITCH,) * 3 if spacing is None else spacing, dtype=float)
    transform = np.eye(4)
    transform[:3,:3] = np.eye(3)[::-1] * spacing
    transform[:3,3] = -(np.array(SHAPE[::-1])-1) * spacing[::-1] / 2
    return dict(axes="ZYX", shape_zyx=list(SHAPE), spacing_zyx_mm=spacing.tolist(),
                frame="scanner_isocenter_xyz_mm", index_zyx_to_xyz_mm=transform.tolist())


def save_volume(data, directory, stem, fmt, *, spacing=None):
    directory.mkdir(parents=True, exist_ok=True)
    metadata = spatial_metadata(spacing)
    dz, dy, dx = metadata["spacing_zyx_mm"]
    if data.shape != SHAPE:
        raise ValueError(f"Unexpected heart volume shape: {data.shape}")
    if fmt not in ("both", "tif", "nii"):
        raise ValueError(f"Unknown output format: {fmt}")
    if fmt in ("both", "tif"):
        tifffile.imwrite(directory / (stem+".tif"), data, imagej=True,
                         resolution=(1/dx, 1/dy), metadata=dict(axes="ZYX", unit="mm",
                         spacing=dz, Info=json.dumps(metadata)))
    if fmt in ("both", "nii"):
        image = nib.Nifti1Image(data, np.array(metadata["index_zyx_to_xyz_mm"]))
        image.header.set_xyzt_units("mm")
        image.set_qform(image.affine, code=1)
        image.set_sform(image.affine, code=1)
        nib.save(image, str(directory / (stem+".nii.gz")))


def check_partner(directory, stem):
    if directory is None:
        return
    nii = directory / (stem + ".nii.gz")
    tif = directory / (stem + ".tif")
    if nii.exists():
        image = nib.load(str(nii))
        if image.shape != SHAPE or not np.allclose(image.affine, spatial_metadata()["index_zyx_to_xyz_mm"], atol=1e-5):
            raise ValueError(f"Partner NIfTI geometry mismatch: {nii}")
    if tif.exists():
        with tifffile.TiffFile(tif) as handle:
            info = (handle.imagej_metadata or {}).get("Info", "{}")
            if handle.series[0].shape != SHAPE or json.loads(info) != spatial_metadata():
                raise ValueError(f"Partner TIFF geometry mismatch: {tif}")
