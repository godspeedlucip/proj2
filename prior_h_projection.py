"""Exact full-detector iso projections used for the H calibration."""
import ctypes as ffi
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import ndimage as nd

import heart_grid as heart
from external_metal_crop import apply_external_metal_crop
from prior_contrast_views import _soft_mask, _legacy_delta
from prior_h_transfer import crop
from utils.tool import TigreTool

DET = (474, 648)
LIBRARY = Path(__file__).resolve().parent / "h_projector" / "projector_h.dll"


@lru_cache(maxsize=1)
def _kernel():
    fn = ffi.CDLL(str(LIBRARY)).projectROI
    p, i = ffi.c_void_p, ffi.c_int
    fn.argtypes = [p, p, p, i, p, i, p, i, i, p]
    fn.restype = i
    return fn


def _project(data, shape, origin, remap, camera, *, local):
    """Use the calibrated iso resampling, detector coordinates and rounding."""
    data = np.ascontiguousarray(data, 'f4') if local else np.asfortranarray(data)
    shape = np.asarray(shape, int)
    if (data.ndim != 3 or (not local and data.dtype != np.int16)
            or np.any(shape <= 0) or 4 * np.prod(shape) >= 2**31-256
            or data.size >= 2**31-256 or camera.shape[1:] != (6,) or not len(camera)):
        raise ValueError("Invalid H projector buffer dimensions or source HU type")
    size = np.array([*data.shape[::-1], *shape[::-1], 0, shape[0]], dtype='i4')
    pitch = np.asarray(heart.PROJECTION_PITCH)
    params = np.r_[remap, pitch[::-1], origin[::-1]].astype('f8')
    half = np.float32(shape[0]) * np.float32(pitch[0]) * np.float32(.5)
    params[-1] = np.float32(np.float32(origin[0]) - half) + half
    cam = np.ascontiguousarray(camera, 'f4')
    views = np.empty((len(cam), *DET), 'f4')
    code = _kernel()(data.ctypes.data, size.ctypes.data, params.ctypes.data, 3 if local else 1,
                     cam.ctypes.data, len(cam), views.ctypes.data, *DET, None)
    if code:
        raise RuntimeError(f"H projector failed with CUDA error {code}")
    return views


def _patch(field, scan, lo, camera):
    valid = np.flatnonzero(field.any(axis=(1, 2)))
    if not valid.size:
        return np.zeros((len(camera), *DET), 'f4')
    start = max(0, valid[0] - 1)
    field = field[start:valid[-1]+2]
    first = lo + [start, 0, 0]
    plan = scan.plan
    begin = np.maximum(0, np.floor((first-plan.offset-1)/plan.stride).astype(int)-1)
    end = np.minimum(plan.shape, np.ceil((first+field.shape-plan.offset)/plan.stride).astype(int)+2)
    shape = end - begin
    remap = np.r_[plan.stride[::-1], (plan.offset + begin*plan.stride - first)[::-1]]
    origin = plan.off_origin + (begin + (shape-plan.shape)/2) * heart.PITCH
    return _project(field, shape, origin, remap, camera, local=True)


def _distances(z, pitch, shape):
    boxes = {}
    for phase in z["label_phases"]:
        support = z[f"lv_p{phase}"]
        low = z[f"lv_lo{phase}"]
        boxes[int(phase)] = low, low + support.shape, support
    pad = np.ceil(2.5/pitch).astype(int)
    lo = np.maximum(np.min([v[0] for v in boxes.values()], 0) - pad, 0)
    hi = np.minimum(np.max([v[1] for v in boxes.values()], 0) + pad, shape)
    fields = {}
    for phase, (start, end, support) in boxes.items():
        mask = np.zeros(hi-lo, bool)
        mask[crop(start-lo, end-lo)] = support
        fields[phase] = (nd.distance_transform_edt(mask, sampling=pitch)
                         - nd.distance_transform_edt(~mask, sampling=pitch)).astype('f4')
    return lo, hi, fields


def _read(path, scan):
    img = heart.source_image(path, scan.reference)
    try:
        from isal import igzip
    except ImportError:
        hu = np.asanyarray(img.dataobj)
    else:
        proxy = img.dataobj
        if proxy.slope != 1 or proxy.inter != 0:
            raise ValueError(f"Expected calibrated int16 HU source: {path}")
        buf = igzip.decompress(path.read_bytes())
        hu = np.frombuffer(buf, dtype=proxy.dtype, count=np.prod(proxy.shape),
                           offset=proxy.offset).reshape(proxy.shape, order=proxy.order)
    return apply_external_metal_crop(hu, path, scan.settings.external_metal_crop_csv)


def project(scan, paths, groups, z, spec, bank, shift):
    """Project T, historical window input and Q. Keep Q before any beta change."""
    pitch = np.asarray(scan.spacing, float) * scan.grid.scale
    if not np.allclose(pitch, spec["scaled_source_pitch_mm"], atol=1e-8, rtol=0):
        raise ValueError("H source spacing changed")
    lo, hi, fields = _distances(z, pitch, scan.reference.shape)
    anchors = z["anchor_z0"] - lo[0]
    axis = np.arange(hi[0] - lo[0])
    hats = np.array([np.interp(axis, anchors, v) for v in np.eye(8)], 'f4')
    zreal = np.interp(axis, anchors, bank["centers"][:, 0])
    qtab = np.column_stack([np.interp(zreal, bank["real_z0"], v) for v in bank["quantiles"].T])
    low, high = z["high_lo"], z["high_hi"]
    camera = np.zeros((600, 6), 'f4')
    camera[:, 0] = scan.angles
    camera[:, 1:3] = [scan.settings.dso_mm, scan.settings.dsd_mm]
    if not np.array_equal(scan.angles, z['angle_rad']):
        raise ValueError("H projection angles changed")
    plan = scan.plan
    remap = np.r_[plan.stride[::-1], plan.offset[::-1]]
    dynamic = np.empty((600, *DET), 'f4')
    historical = np.empty_like(dynamic)
    material = np.empty_like(dynamic)
    water = np.float32(.020)
    for ph, path in paths.items():
        ids = groups[ph]
        cam = camera[ids]
        hu = _read(path, scan)
        base = _project(hu, plan.shape, plan.off_origin, remap, cam, local=False)
        high_mask = np.unpackbits(z[f'high_p{ph}'], count=int(np.prod(high-low))).reshape(high-low).view(bool)
        extra = np.clip(TigreTool.hu_to_mu(hu[crop(low, high)]) - water, 0, .020) * high_mask
        material[ids] = _patch(extra, scan, low, cam)
        mu = TigreTool.hu_to_mu(hu[crop(lo, hi)])
        del hu, extra
        soft = _soft_mask(ph, fields, 1.4)
        inc = soft * np.maximum(mu - water, 0)
        delta = _legacy_delta(soft, mu, qtab, bank["q"])
        old = base + _patch(delta, scan, lo, cam)
        change = np.zeros_like(old)
        for j, hat in enumerate(hats):
            h = hat[:, None, None]
            change += _patch(inc*h, scan, lo, cam) * z["modulation"][ids, j, None, None].astype('f4')
            old += _patch(soft*h, scan, lo, cam) * shift[ids, j, None, None]
        dynamic[ids] = base + change
        historical[ids] = old
        print(f"  H phase {ph:02d}: projected {len(ids)} views", flush=True)
    return dynamic, historical, material
