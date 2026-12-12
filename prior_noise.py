"""NC_PG_1: signal-dependent, spatially correlated detector noise for full heart Priors."""
from __future__ import annotations

import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage as nd
from scipy.optimize import minimize_scalar

import heart_grid as heart
from external_metal_crop import apply_external_metal_crop
from utils.tool import ProjectionTool, TigreTool


# Zero-based simulated Z indices corresponding to the 12 NC calibration levels.
TRAIN_Z = (90, 94, 98, 102, 112, 116, 138, 142, 152, 156, 160, 164)
SCALES_MM = (.30, .60)


@dataclass(frozen=True)
class PriorNoise:
    profile: str
    factor: float
    image_gain: str | float
    seed_a: int
    seed_b: int
    fdk_gain: float
    pg_gain: float
    read_sd: float
    pedestal: int
    floor: int
    ceiling: int
    gate_log: float
    sigma: tuple
    lut: np.ndarray
    target: tuple
    scale: float
    center: tuple
    spacing: tuple
    phases: int
    views: np.ndarray
    signature: dict

    def check_mapping(self, indices):
        expected = self.views[f"phase_{self.phases}"]
        for phase in range(1, self.phases + 1):
            if not np.array_equal(indices[phase], np.flatnonzero(expected == phase)):
                raise ValueError("cycle.csv phase mapping differs from the noise calibration")


def load_noise(csv_path: Path, series: str, profile: str, settings, directory: Path,
               *, projection_only: bool = False) -> PriorNoise:
    """Resolve one calibration by full relative path, including nested Round 5 series."""
    grid = settings.heart_grid
    if grid is None or profile not in ("iso", "native"):
        raise ValueError("--prior-noise requires calibrated heart_only settings")
    if (settings.n_detector != (474, 648) or settings.n_projections != 600
            or settings.d_detector_mm != (.616, .616) or settings.angle_span_deg != 300
            or (settings.dso_mm, settings.dsd_mm) != (750., 1250.)
            or (settings.padding_row_pixels, settings.padding_col_pixels) != (100, 100)
            or (settings.min_phase, settings.max_phase) != (1, 10)
            or not settings.external_metal_crop_csv):
        raise ValueError("Acquisition differs from NC_PG_1 heart settings")
    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r.get("series", "").strip() == series]
    if len(rows) != 1 or rows[0].get("prior_noise_model") != "NC_PG_1":
        raise ValueError(f"Expected one NC_PG_1 calibration for {series} in {csv_path}")
    row = rows[0]
    fields = {k.removeprefix("prior_noise_"): v for k, v in row.items() if k.startswith("prior_noise_")}
    view_path = csv_path.parent / fields["views_csv"]
    views = np.genfromtxt(view_path, delimiter=",", names=True, encoding="utf-8-sig")
    if (views.shape != (600,) or not np.array_equal(views["view0"], np.arange(600))
            or not np.isfinite(views.view(np.float64)).all()
            or np.any(views["incident_net_adu"] <= 0)
            or np.any(views["native_dso_mm"] <= 0)
            or np.any(views["native_dsd_mm"] <= views["native_dso_mm"])):
        raise ValueError(f"Invalid 600-view calibration: {view_path}")

    def vector(name, length):
        values = np.asarray(json.loads(fields[name]), dtype=float)
        if values.shape != (length,) or not np.isfinite(values).all():
            raise ValueError(f"Invalid prior_noise_{name} for {series}")
        return tuple(values.tolist())

    lut = np.array([vector(k, 7) for k in ("knots_adu", "mixed_sd_adu", "rho_y", "rho_x")])
    # The LV study refits transmission and never asks for an image-domain mask fit.
    gain = "projection_only" if projection_only else fields[profile + "_image_gain"]
    if gain not in ("fit", "projection_only"):
        gain = float(gain)
        if not np.isfinite(gain) or gain <= 0:
            raise ValueError(f"Invalid {profile} image gain for {series}")
    native = profile == "native"
    masks = sorted(directory.glob("IM?????_mask.nii.gz")) if gain == "fit" else []
    if gain == "fit" and not masks:
        raise FileNotFoundError(f"No heart masks for image gain fit in {directory}")
    signature = dict(profile=profile, model=fields["model"], filter="ram_lak", fields=fields,
                     views_sha256=hashlib.sha256(view_path.read_bytes()).hexdigest(),
                     masks={p.name: [p.stat().st_size, p.stat().st_mtime_ns] for p in masks},
                     pedestal=int(row["noise_pedestal_adu"]), ceiling=int(row["noise_ceiling_adu"]))
    cfg = PriorNoise(
        profile, float(fields[profile + "_f"]), gain, int(fields["seed_a"]), int(fields["seed_b"]),
        float(fields["fdk_gain"]), float(fields["pg_gain_adu_per_count"]), float(fields["read_sd_adu"]),
        signature["pedestal"], int(fields["net_floor_adu"]), signature["ceiling"],
        float(fields["gate_log"]), vector("sigma_yx_px", 2), lut, vector("target_mad_030_060", 2),
        float(fields["native_scale"]) if native else grid.scale,
        vector("native_center_zyx", 3) if native else grid.center,
        vector("native_spacing_zyx_mm", 3) if native else (heart.PITCH,) * 3,
        int(fields["native_phases"]) if native else 10, views, signature,
    )
    positive = np.array([cfg.factor, cfg.pg_gain, cfg.read_sd, cfg.gate_log, cfg.fdk_gain,
                         cfg.scale, *cfg.spacing, *cfg.target])
    if (not np.isfinite(positive).all() or np.any(positive <= 0)
            or cfg.phases not in (10, 11) or min(cfg.sigma) < 0
            or cfg.spacing[0] != heart.PITCH or cfg.spacing[1] != cfg.spacing[2]
            or cfg.seed_a == cfg.seed_b or min(cfg.seed_a, cfg.seed_b) < 0
            or not (cfg.floor >= 1 and 0 <= cfg.pedestal < cfg.ceiling - cfg.floor)
            or cfg.pedestal >= lut[0, 0] or np.any(np.diff(lut[0]) <= 0)
            or np.any(lut[1] <= 0) or np.any(np.abs(lut[2:]) >= 2**-.5)):
        raise ValueError(f"Invalid NC_PG_1 parameters for {series}")
    return cfg


def _readout(mean, seed, view, cfg):
    # This legacy helper also imports the reconstruction entry point.
    from simulate_real_projection_noise import correlate_axis, variance_at

    rng = np.random.default_rng(np.random.SeedSequence([seed, int(view)]))
    signal = np.maximum(mean - cfg.pedestal, 1).astype(np.float32)
    shot = rng.poisson(signal / cfg.pg_gain).astype(np.float32) * cfg.pg_gain - signal
    error = shot + cfg.read_sd * rng.standard_normal(mean.shape, dtype=np.float32)
    unit = error / np.sqrt(cfg.pg_gain * signal + cfg.read_sd ** 2)
    knots, sd, ry, rx = cfg.lut
    denom = 1.
    for axis, curve in ((-2, ry), (-1, rx)):
        rho = np.interp(mean, knots, curve).astype(np.float32)
        unit = correlate_axis(unit, rho, axis)
        denom = denom * (1 - rho)
    perturbation = unit * np.sqrt(variance_at(mean, knots, sd, cfg.pedestal) / denom)
    return np.rint(np.clip(mean + perturbation, cfg.pedestal + cfg.floor, cfg.ceiling)) - cfg.pedestal


def projection_delta(line, view, cfg):
    """One signed log perturbation. 'view' is the global zero-based view, not a phase index."""
    if not 0 <= view < len(cfg.views) or not np.isfinite(line).all() or line.min() < 0:
        raise ValueError(f"Invalid line integrals or view ID {view}")
    gate = np.clip(line / cfg.gate_log, 0, 1)
    signal = np.float32(cfg.views["incident_net_adu"][view]) * np.exp(-line)
    signal *= np.exp(np.float32(np.log(cfg.factor)) * gate * gate)
    mean = signal + cfg.pedestal
    a = _readout(mean, cfg.seed_a, view, cfg)
    b = _readout(mean, cfg.seed_b, view, cfg)
    return nd.gaussian_filter(np.log(b / a) * np.float32(2**-.5), cfg.sigma)


def noise_stack(lines, cfg):
    if lines.shape != (600, 474, 648) or lines.dtype != np.float32:
        raise ValueError("NC_PG_1 expects unpadded float32 detector line integrals")
    delta = np.empty_like(lines)

    def sample(i):
        delta[i] = projection_delta(lines[i], i, cfg)

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(sample, range(len(lines))))
    return delta


def _native_geometry(cfg, settings, ids, shape, pitch, detector, offset):
    pose = cfg.views[ids]
    geo = heart.scanner_geometry(settings, shape, pitch, detector)
    geo.DSO = pose["native_dso_mm"].astype(np.float32)
    geo.DSD = pose["native_dsd_mm"].astype(np.float32)
    geo.rotDetector = np.column_stack((-pose["native_theta_rad"], np.zeros((len(ids), 2)))).astype(np.float32)
    geo.offDetector = np.column_stack((pose["native_v_mm"], pose["native_u_mm"])).astype(np.float32)
    geo.offOrigin = np.asarray(offset, np.float32)
    return geo


def _native_double_xy(mu):
    """Bilinear x then y, with float32 rounding at each step as in the native GPU trial."""
    z, h, w = mu.shape
    expanded = np.empty((z, 2*h, 2*w), np.float32)

    def upsample(i):
        x = np.empty((h, 2*w), np.float32)
        low, high = mu[i] * .25, mu[i] * .75
        x[:, 1::2] = high
        x[:, ::2] = high
        x[:, 1:-1:2] += low[:, 1:]
        x[:, 2::2] += low[:, :-1]
        x[:, 0] += low[:, 0]
        x[:, -1] += low[:, -1]
        low, high = x * .25, x * .75
        y = expanded[i]
        y[::2] = high
        y[1::2] = high
        y[1:-1:2] += low[1:]
        y[2::2] += low[:-1]
        y[0] += low[0]
        y[-1] += low[-1]

    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(upsample, range(z)))
    return expanded


class NativePriorScan:
    """Replay the native-spacing study with measured poses, independently of the iso GT pipeline."""
    def __init__(self, path, settings, cfg):
        self.reference = heart.source_image(path)
        self.settings = settings
        self.cfg = cfg
        self.angles = cfg.views["native_angle_rad"].astype(np.float32)
        self.pitch = np.asarray(self.reference.header.get_zooms()[:3], float) * cfg.scale
        self.origin = ((np.array(self.reference.shape) - 1) / 2 - cfg.center) * self.pitch
        detector = np.array(settings.n_detector) + 2 * np.array([settings.padding_row_pixels,
                                                                settings.padding_col_pixels])
        self.roi = _native_geometry(cfg, settings, np.arange(600), heart.SHAPE, cfg.spacing,
                                    detector, np.zeros(3))

    def project_views(self, path, ids):
        image = heart.source_image(path, self.reference)
        hu = apply_external_metal_crop(np.asanyarray(image.dataobj), path,
                                       self.settings.external_metal_crop_csv)
        mu = TigreTool.hu_to_mu(hu)
        del hu
        expanded = _native_double_xy(mu)
        del mu
        geo = _native_geometry(self.cfg, self.settings, ids, expanded.shape,
                               self.pitch / [1, 2, 2], self.settings.n_detector, self.origin)
        return TigreTool.project_tigre(expanded, geo, self.angles[ids], projection_type="interpolated")


def _ram_lak(lines, scan, *, noise):
    import tigre.algorithms as alg

    h, w = scan.settings.padding_row_pixels, scan.settings.padding_col_pixels
    if noise:
        padded = np.pad(lines, ((0, 0), (h, h), (w, w)), mode="constant")
    elif isinstance(scan, NativePriorScan):
        # The archived forward model keeps the far-edge samples in their original order.
        rows = ProjectionTool.pad_linatech(lines, h)
        padded = ProjectionTool.pad_linatech(rows.transpose(0, 2, 1), w).transpose(0, 2, 1)
        padded = np.ascontiguousarray(padded)
        del rows
    else:
        padded = heart.pad_detector(lines, h, w)
    image = alg.fdk(padded, scan.roi, scan.angles, filter="ram_lak", dowang=False)
    if image.shape != heart.SHAPE or not np.isfinite(image).all():
        raise ValueError("Invalid Ram-Lak reconstruction")
    return np.asarray(image, dtype=np.float32)


def _heart_mask(directory, scan, cfg):
    pitch = np.asarray(scan.reference.header.get_zooms()[:3], float) * cfg.scale
    stride = np.asarray(cfg.spacing) / pitch
    offset = np.array(cfg.center) - (np.array(heart.SHAPE) - 1) * stride / 2
    mask = np.zeros(heart.SHAPE, bool)
    for filename in cfg.signature["masks"]:
        image = heart.source_image(directory / filename, scan.reference)
        labels = nd.affine_transform(np.asanyarray(image.dataobj), np.diag(stride), offset,
                                     output_shape=heart.SHAPE, order=0, prefilter=False)
        mask |= labels > 0
    return mask


def _aligned(frame, pitch, order):
    if pitch == heart.PITCH:
        return frame
    factor = heart.PITCH / pitch
    n = int(len(frame) / factor)
    offset = (np.array(frame.shape) - 1) / 2 - (n - 1) * factor / 2
    return nd.affine_transform(frame, np.eye(2) * factor, offset, output_shape=(n, n), order=order)


def _patches(base, mask):
    smooth = nd.gaussian_filter(base, 1.4 / heart.PITCH)
    grad = np.hypot(*np.gradient(smooth))
    candidates = []
    for y in range(18, len(base) - 17, 6):
        for x in range(18, len(base) - 17, 6):
            box = np.s_[y-16:y+16, x-16:x+16]
            if mask[box].mean() < .95:
                continue
            lo, hi = np.percentile(smooth[box], [10, 90])
            if lo >= .017 and hi <= .028:
                candidates.append((grad[box].mean(), y, x))
    keep = max(3, min(12, round(.58 * len(candidates))))
    return [(y, x) for _, y, x in sorted(candidates)[:keep]]


def _bands(image, sites):
    def sample(scale):
        high = image - nd.gaussian_filter(image, scale / heart.PITCH)
        return np.stack([high[y-16:y+16, x-16:x+16] for y, x in sites])
    return np.stack([sample(scale) for scale in SCALES_MM])


def _amplitude(values):
    center = np.median(values, axis=(-1, -2), keepdims=True)
    return 1.4826 * np.median(np.median(abs(values - center), axis=(-1, -2)), axis=-1)


def fit_image_gain(clean, frozen, mask, cfg):
    """Fit one multiplier for the entire Prior. Patch selection only sees clean tissue."""
    patches = []
    used = []
    for z in TRAIN_Z:
        base = _aligned(clean[z], cfg.spacing[1], 3)
        sites = _patches(base, _aligned(mask[z], cfg.spacing[1], 0))
        if len(sites) < 3:
            continue
        added = _aligned(frozen[z], cfg.spacing[1], 3) - base
        patches.append((_bands(base, sites), _bands(added, sites)))
        used.append(z)
    if len(patches) < 6:
        return 1., "projection_only_insufficient_tissue", used

    def loss(gain):
        mad = np.array([_amplitude(b + np.float32(gain) * d) for b, d in patches])
        return float(np.mean(np.log(np.maximum(mad, 1e-12) / cfg.target) ** 2))

    result = minimize_scalar(loss, method="bounded", bounds=(0., 4.), options={"xatol": .00005})
    if not result.success or not .001 < result.x < 3.999:
        return 1., "projection_only_fit_out_of_bounds", used
    return float(result.x), "fitted_on_prior", used


def combine(clean, change, cfg, mask=None):
    """Keep the two-stage float32 arithmetic of the ten-case experiment."""
    frozen = clean + np.float32(cfg.fdk_gain) * change
    used = []
    if cfg.image_gain == "fit":
        gain, source, used = fit_image_gain(clean, frozen, mask, cfg)
    elif cfg.image_gain == "projection_only":
        gain, source = 1., "projection_only"
    else:
        gain, source = cfg.image_gain, "calibration_csv"
    result = frozen if gain == 1. else clean + np.float32(gain) * (frozen - clean)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite noisy Prior")
    return result, dict(profile=cfg.profile, model=cfg.signature["model"], factor=cfg.factor,
                        seed_a=cfg.seed_a, seed_b=cfg.seed_b, fdk_gain=cfg.fdk_gain,
                        image_gain=gain, image_gain_source=source, fit_z0=used,
                        combined_gain=gain * cfg.fdk_gain)


def reconstruct(lines, scan, polynomial, cfg, directory):
    """Reconstruct the full-view background and the signed perturbation separately."""
    from series_calibration import apply_reconstruction_calibration

    clean = _ram_lak(lines, scan, noise=False)
    if cfg.profile == "native":
        clean = np.polyval(polynomial, clean).astype(np.float32)
    else:
        clean = apply_reconstruction_calibration(clean, polynomial)
    change = _ram_lak(noise_stack(lines, cfg), scan, noise=True)
    mask = _heart_mask(directory, scan, cfg) if cfg.image_gain == "fit" else None
    noisy, info = combine(clean, change, cfg, mask)
    return clean, noisy, info
