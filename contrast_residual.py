"""Projection-space transfer of the measured, LV-associated contrast residual.

The only inputs shared between subjects are scanner calibration and the two
measured residual banks. All projection arrays are indexed [view, row, column].
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import ndimage as nd

LEVELS = np.array([113, 131, 151, 160, 171, 191, 211, 222, 231])
DEFAULTS = {
    "gain": 1.,
    "sigma_views": 32.,
    "sigma_balanced_px": .85,
    "sigma_coherent_px": 2.65,
    "gate_sigma_px": 6.,
    "gate_factor": .36,
    "gate_threshold": .02,
    "periphery": .16,
    "window_taper_px": 24.,
    "direction_gains": [
        .9000271866558034, .9321902725445831, .9165350633407715,
        .8997294650706231, .9492489289447164, 1.2017566756739653,
        1.365687674905207, 1.1598731236855961, .9682421625963387,
        .8913958887251614, .8305045763538241, .8330091440845959,
    ],
    "transition": [185., 38.],
    "envelope": [1.04, .325, 168., 18., .35],
    "balanced_weights": [2.65, -.55],
    "coherent_weights": [.45, .9],
    "detail_weights": [.42, -.145],
    "legacy_gain": .78,
    "legacy_transfer": [.10000000149011612, .375, 2.7799999713897705],
    "legacy_angular": [.5764414072036743, -1.0592453479766846, -.9187638759613037],
    "legacy_split_sigma_px": 8.,
    "legacy_spatial": [1.3984536462799741, 1.2074788147427737,
                       .09912341862859503, 1.03568022774948],
    "legacy_coefficients": [.8877851971066224, 1.5060204957464973, 43.158554757914246,
                            25.06773725813885, 6.46560274920815, 3.6282884391704484],
}


def _validated(params):
    extra = set(params) - set(DEFAULTS)
    if extra:
        raise ValueError(f"Unknown structure parameters: {sorted(extra)}")
    cfg = {**DEFAULTS, **params}
    for name, default in DEFAULTS.items():
        value = np.asarray(cfg[name], dtype=float)
        if value.shape != np.shape(default) or not np.isfinite(value).all():
            raise ValueError(f"Invalid structure parameter {name}")
        cfg[name] = value.tolist()
    positive = ('sigma_views', 'sigma_balanced_px', 'sigma_coherent_px', 'gate_sigma_px',
                'gate_factor', 'window_taper_px', 'legacy_split_sigma_px')
    if (min(cfg[n] for n in positive) <= 0 or not 0 <= cfg['periphery'] <= 1
            or cfg['envelope'][3] <= 0 or cfg['transition'][1] <= 0
            or min(cfg['direction_gains']) <= 0
            or min(cfg['gain'], cfg['legacy_gain'], cfg['gate_threshold']) < 0):
        raise ValueError("Invalid structure gains, gate or filter widths")
    return cfg


def _window(taper):
    y, x = np.mgrid[-56:57, -56:57]
    factor = np.clip((56 - np.hypot(y, x)) / taper, 0, 1)
    return (.5 - .5 * np.cos(np.pi * factor)).astype('f4')


def _smoothstep(t):
    return t * t * (3 - 2 * t)


def _remove_slow_views(fields, sigma, pool):
    """Temporal high-pass on fixed detector coordinates. Bound scratch memory."""
    def subtract(first):
        slab = fields[:, first:first+16]
        slab -= nd.gaussian_filter1d(slab, sigma, axis=0, mode='nearest')

    list(pool.map(subtract, range(0, fields.shape[1], 16)))


def _legacy_detail(dynamic, legacy, tracks, angles, paired, donor, cfg, pool):
    """Recompute the earlier structure-only log perturbation for this subject.

    The historical sequence reconstructed several intermediate images. Only its
    line-integral arithmetic is needed here, including float32 rounding at each
    addition. Its detector noise and intensity response never enter this branch.
    """
    integer = np.rint(tracks).astype(int)
    y0, x0 = integer.min((0, 1)) - 60
    y1, x1 = integer.max((0, 1)) + 61
    roi = np.s_[:, y0:y1, x0:x1]
    target, old = dynamic[roi], legacy[roi]
    frame_count, height, width = old.shape
    rows = np.arange(y0, y1, dtype='f4')[:, None]
    win = _window(13)
    y, x = np.mgrid[-56:57, -56:57]
    bundle = (win * np.exp(-.5 * ((x/22.)**2 + (y/46.)**2))).astype('f4')
    taper = (np.exp(-.5 * ((x/22.)**2 + (y/30.)**2))
             * (.5 - .5 * np.cos(np.pi * np.clip((56 - np.hypot(y, x)) / 25, 0, 1)))).astype('f4')
    # Original paired transfer, angular screen and two detector bandwidths.
    detector_gain, basal, apical = cfg['legacy_transfer']
    c0, c1, c2, c3 = cfg['legacy_spatial']
    p0, p1, p2 = cfg['legacy_angular']
    cs, sn = np.cos(2*angles), np.sin(2*angles)
    angle_gain = p0 + p1*cs + p2*sn
    alpha = np.clip((LEVELS - 169) / 44, 0, 1)
    patch_gain = (1-alpha)*basal + alpha*apical
    # Convolve with the original detector boundary condition, then crop. The
    # crop itself is too narrow to be used as a reflecting boundary here.
    first = np.empty(old.shape, dtype='f4')
    broad = np.empty_like(first)
    narrow = np.empty_like(first)

    def components(i):
        wt, local, texture, low, high = np.zeros((5, height, width), 'f4')
        patch = donor[:, i].astype('f4')
        hp = patch - nd.gaussian_filter(patch, (0, 3, 3))
        for j, (v, u) in enumerate(integer[:, i]):
            r, c = v - y0, u - x0
            sl = np.s_[r-56:r+57, c-56:c+57]
            wt[sl] += win
            local[sl] += win * patch_gain[j] * paired[j, i].astype('f4')
            texture[sl] += win * patch[j]
            low[sl] += bundle * patch[j]
            high[sl] += taper * hp[j]
        broad[i] = low / np.maximum(wt, 1)
        narrow[i] = nd.gaussian_filter(high / np.sqrt(.64 + wt*wt), .55)
        a, b = integer[[4, 6], i, 0]
        depth = np.clip((rows-a)/(b-a), 0, 1)
        signal = ((1 + depth*angle_gain[i])*local + detector_gain*texture) / np.maximum(1, wt)
        p = old[i]
        gate = np.clip((p-1)/2, 0, 1)
        signal = np.maximum(signal*gate*gate*(3-2*gate), -p/2.5)
        detector = np.zeros(legacy.shape[1:], 'f4')
        detector[y0:y1, x0:x1] = signal
        smooth = nd.gaussian_filter(detector, cfg['legacy_split_sigma_px'])[y0:y1, x0:x1]
        change = (c0 + (c2-c0)*depth)*smooth + (c1 + (c3-c1)*depth)*(signal-smooth)
        first[i] = np.maximum(p + change, 0) - p

    list(pool.map(components, range(frame_count)))
    _remove_slow_views(broad, 3.5, pool)
    _remove_slow_views(narrow, 4.5, pool)
    # Split the paired signal into slow and fast inter-view changes.
    slow_signal = nd.gaussian_filter1d(first, 6, axis=0, mode='nearest')
    w = np.asarray(cfg['legacy_coefficients'], dtype='f4')

    def mix(i):
        p = old[i]
        a, b = tracks[[2, 6], i, 0]
        z = _smoothstep(np.clip((rows-a)/(b-a), 0, 1))
        slow = .55*(1-z) + .08*z
        fast = .90*(1-z) + .64*z
        change = slow*first[i] + (fast-slow)*(first[i]-slow_signal[i])
        revised = np.maximum(p + change, 0) - p

        gate = np.clip((p-1)/1.2, 0, 1)
        gate *= gate * (3-2*gate)
        wide = nd.gaussian_filter(broad[i], 3.) * gate
        high = narrow[i] * gate
        a, b = integer[[3, 6], i, 0]
        tip = _smoothstep(np.clip((rows-a)/(b-a), 0, 1))
        thin = (w[2]*(high*(1-tip)) + w[3]*(high*tip)
                + w[4]*(high*cs[i]) + w[5]*(high*sn[i]))
        residual = w[0]*revised + w[1]*wide
        residual += .88*thin + .90*(thin-nd.gaussian_filter(thin, 1.2))
        residual = 1.35*np.tanh(residual/1.35)
        projected = np.maximum(p + residual, 0) - p
        first[i] = np.maximum(target[i] + np.float32(cfg['legacy_gain'])*projected, 0) - target[i]

    list(pool.map(mix, range(frame_count)))
    return roi, first

def _axial_weights(level, cfg):
    begin, span = cfg['transition']
    t = _smoothstep(np.clip((level - begin) / span, 0, 1).astype('f4'))
    base, dip, center, width, rise = cfg['envelope']
    amp = base - dip*np.exp(-.5*((level-center)/width)**2) + rise*t
    a, b = cfg['balanced_weights']
    c, d = cfg['coherent_weights']
    e, f = cfg['detail_weights']
    return amp*(a+b*t), amp*(c+d*t), e+f*t


def _blur(patch, sigma):
    import cv2

    return cv2.GaussianBlur(patch, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)


def _map_residual(paired, tracks, roi, cfg, pool):
    """Remove static signal before translating the taper to each moving LV."""
    import cv2

    count = paired.shape[1]
    _, ys, xs = roi
    h, w = ys.stop-ys.start, xs.stop-xs.start
    window = _window(cfg['window_taper_px'])
    signal, norm = np.zeros((2, count, h, w), 'f4')
    # Process a single track at a time instead of materializing both calibration
    # banks as dense float32 copies. The inter-view filter is not circular.
    for j in range(len(tracks)):
        patch = paired[j].astype('f4')
        patch -= cv2.GaussianBlur(
            patch.reshape(count, -1), (1, 0), 0, sigmaY=cfg['sigma_views'],
            borderType=cv2.BORDER_REPLICATE).reshape(patch.shape)

        def place(i):
            v, u = tracks[j, i]
            r, c = int(v)-ys.start, int(u)-xs.start
            sl = np.s_[i, r-56:r+58, c-56:c+58]
            transform = np.array([[1, 0, u-int(u)], [0, 1, v-int(v)]], 'f4')
            signal[sl] += cv2.warpAffine(window*patch[i], transform, (114, 114))
            norm[sl] += cv2.warpAffine(window, transform, (114, 114))

        list(pool.map(place, range(count)))
    np.square(norm, out=norm)
    norm += .64
    np.sqrt(norm, out=norm)
    signal /= norm
    return signal


def structured_projection(dynamic, neutral, tracks, angles, sim_direction, paired, donor,
                          params, legacy_dynamic=None, workers=4):
    """Build new pre-readout log projections without changing any input.

    dynamic is the case's own-mean time-varying projection. neutral has the LV
    filled to the soft-tissue reference. legacy_dynamic is the absolute-target
    projection used *only* by the historic structure gates. angles are in
    radians. sim_direction is the simulated marker direction in degrees.
    """
    cfg = _validated(params)
    n, h, w = dynamic.shape
    angles = np.asarray(angles, dtype='f4')
    sim_direction = np.asarray(sim_direction, dtype=float)
    tracks = np.asarray(tracks, dtype='f4')
    if ((n, h, w) != (600, 474, 648) or dynamic.dtype != np.float32
            or neutral.shape != dynamic.shape or neutral.dtype != np.float32
            or angles.shape != (n,) or sim_direction.shape != (n,)
            or tracks.shape != (9, n, 2)
            or not all(np.isfinite(v).all() for v in (angles, sim_direction, tracks))):
        raise ValueError("Unexpected contrast projection geometry, directions or LV tracks")
    if not np.all(np.diff(tracks[:, :, 0], axis=0) > 0):
        raise ValueError("LV trajectory rows must be strictly increasing")
    y0, x0 = np.floor(tracks.min((0, 1))).astype(int) - 69
    y1, x1 = np.ceil(tracks.max((0, 1))).astype(int) + 70
    if min(y0, x0) < 0 or y1 > h or x1 > w:
        raise ValueError("LV projection window crosses detector boundary")
    roi = np.s_[:, y0:y1, x0:x1]
    result = dynamic.copy()
    sample = dynamic[roi][::4] - neutral[roi][::4]
    valid = sample[sample > cfg['gate_threshold']]
    if not valid.size or not cfg['gain']:
        return result, dict(applied=False, reason='no_enhancement' if not valid.size else 'zero_gain')
    if paired.shape != (9, n, 113, 113) or donor.shape != paired.shape:
        raise ValueError("Expected paired and donor banks of shape (9,600,113,113)")
    thickness = float(np.quantile(valid, .95))
    del sample, valid
    # Direction affects the two new scale weights only. Frame times do not shift.
    phi = (sim_direction + 90) % 180
    gain = np.interp(phi, np.arange(12)*15., cfg['direction_gains'], period=180).astype('f4')
    level = np.array([np.interp(np.arange(y0, y1), y, LEVELS)
                      for y in tracks[:, :, 0].T], dtype='f4')[:, :, None]
    c1, c2, cd = _axial_weights(level, cfg)
    peak = np.zeros(n)
    energy = np.zeros(n)
    clips = np.zeros(n, dtype=np.int64)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        if cfg['legacy_gain'] and np.any(cd):
            if (legacy_dynamic is None or legacy_dynamic.shape != dynamic.shape
                    or legacy_dynamic.dtype != np.float32):
                raise ValueError("The LV detail term requires the absolute-target projections")
            sl, detail = _legacy_detail(dynamic, legacy_dynamic, tracks, angles, paired, donor, cfg, pool)
            dy, dx = sl[1].start - y0, sl[2].start - x0
            inner = np.s_[dy:dy+detail.shape[1], dx:dx+detail.shape[2]]
        else:
            detail = None
        field = _map_residual(paired, tracks, roi, cfg, pool)

        def build(i):
            p = result[roi][i]
            excess = np.maximum(p-neutral[roi][i], 0)
            gate = np.clip(_blur(excess, cfg['gate_sigma_px']) / (thickness*cfg['gate_factor']), 0, 1)
            f = field[i] * (cfg['periphery'] + (1-cfg['periphery'])*_smoothstep(gate))
            delta = gain[i]*(c1[i]*_blur(f, cfg['sigma_balanced_px'])
                             + c2[i]*_blur(f, cfg['sigma_coherent_px']))
            if detail is not None:
                delta[inner] += cd[i, inner[0]]*detail[i]
            delta *= np.float32(cfg['gain'])
            if not np.isfinite(delta).all():
                raise ValueError(f"Non-finite LV residual at view {i}")
            p += delta
            peak[i] = abs(delta).max()
            energy[i] = np.mean(delta**2, dtype=float)
            clips[i] = np.count_nonzero(p < 0)

        list(pool.map(build, range(n)))
    np.maximum(result, 0, out=result)
    return result, dict(applied=True, thickness_q95=thickness, peak_log=float(peak.max()),
                        roi_rms_log=float(np.sqrt(energy.mean())), negative_clips=int(clips.sum()))
