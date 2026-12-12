"""H-iso spatial transfer. Use precisely the float32 operation order of calibration."""
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from scipy import ndimage as nd

from contrast_residual import LEVELS as PAGES


def crop(low, high):
    return tuple(slice(a, b) for a, b in zip(low, high))


def response(y):
    t = np.clip((y - 185.0) / 38.0, 0, 1).astype('f4')
    t = t * t * (3 - 2 * t)
    a = 1.04 - 0.325 * np.exp(-0.5 * ((y - 168.0) / 18.0) ** 2) + 0.35 * t
    return (a * (2.65 - 0.55 * t), a * (0.45 + 0.9 * t), 0.42 - 0.145 * t)

def blur(a, s):
    return cv2.GaussianBlur(a, (0, 0), s, borderType=cv2.BORDER_REFLECT)

def temporal(x, s):
    return cv2.GaussianBlur(x.reshape(600, -1), (1, 0), 0, sigmaY=s, borderType=cv2.BORDER_REPLICATE).reshape(x.shape)

def prepare_bank(ref):
    paired = ref['paired'].astype('f4')
    fast = ref['donor'].astype('f4')

    def high(a):
        return a - nd.gaussian_filter(a, (0, 3, 3))
    with ThreadPoolExecutor(5) as pool:
        diff = np.stack(list(pool.map(high, fast)))
        wide = np.stack(list(pool.map(lambda a: a - temporal(a, 32.0), paired)))
    (y, x) = np.mgrid[-56:57, -56:57]


    def win(w):
        return 0.5 - 0.5 * np.cos(np.pi * np.clip((56 - np.hypot(y, x)) / w, 0, 1))
    window = win(13).astype('f4')
    bundle = (window * np.exp(-0.5 * ((x / 22.0) ** 2 + (y / 46.0) ** 2))).astype('f4')
    taper = (np.exp(-0.5 * ((x / 22.0) ** 2 + (y / 30.0) ** 2)) * win(25)).astype('f4')
    return (paired, fast, diff, wide, window, bundle, taper, win(24).astype('f4'))

def _transfer(m, dyn, old, excess, offset, model, bank):
    """Move donor windows with per-phase tracks, then mix spatial and temporal bands."""
    (paired, fast, diff, wide, win, bundle, taper, ww) = bank
    shape = np.array(dyn.shape[1:])
    a0 = m['roi_start']
    a1 = m['roi_stop']
    lower = np.maximum(a0, offset)
    upper = np.minimum(a1, offset + shape)
    target = (slice(None),) + crop(lower - offset, upper - offset)
    inside = crop(lower - a0, upper - a0)
    tracks = m['tracks']
    tr = np.rint(tracks).astype(int)
    legacy_box = crop(np.maximum(0, tr.min((0, 1)) - 60 - offset), np.minimum(shape, tr.max((0, 1)) + 61 - offset))
    angle = m['angle_rad']
    (k0, k1, k2) = model['angular']
    angular = k0 + k1 * np.cos(2 * angle) + k2 * np.sin(2 * angle)
    (w, basal, apical) = model['weights']
    coeff = model['legacy']
    (c0, c1, c2, c3) = model['structure_coefficients']
    zfac = np.clip((PAGES - 169) / 44, 0, 1)
    y = np.arange(offset[0], offset[0] + shape[0], dtype='f4')[:, None]

    def depth(i, j, k, rounding=True):
        (a, b) = (tr if rounding else tracks)[[j, k], i, 0]
        return np.clip((y - a) / (b - a), 0, 1)
    (raw, high, first) = [np.empty_like(dyn) for _ in range(3)]
    broad = np.empty_like(dyn[target])


    # Window overlap, per-view geometry, and the two path-gated wide components.
    def place(i):
        (norm, local, detail, acc, total) = np.zeros((5, *shape), 'f4')
        (a, b) = np.zeros((2, *a1 - a0), 'f4')
        for (j, (r, x)) in enumerate(tr[:, i]):
            corner = np.array([r, x]) - offset - 56
            lo = np.maximum(0, corner)
            hi = np.minimum(shape, corner + 113)
            if np.all(hi > lo):
                dst = crop(lo, hi)
                sl = crop(lo - corner, hi - corner)
                norm[dst] += win[sl]
                local[dst] += win[sl] * ((1 - zfac[j]) * basal + zfac[j] * apical) * paired[j, i][sl]
                detail[dst] += win[sl] * fast[j, i][sl]
                acc[dst] += bundle[sl] * fast[j, i][sl]
                total[dst] += taper[sl] * diff[j, i][sl]
            (u, v) = tracks[j, i]
            (iy, ix) = (int(u), int(v))
            corner = np.array([iy, ix]) - a0 - 56
            dst = crop(corner, corner + 114)
            assert (corner >= 0).all() and (corner + 114 <= a1 - a0).all()
            trans = np.array([[1, 0, v - ix], [0, 1, u - iy]], 'f4')
            a[dst] += cv2.warpAffine(ww * wide[j, i], trans, (114, 114))
            b[dst] += cv2.warpAffine(ww, trans, (114, 114))
        raw[i] = acc / np.maximum(norm, 1)
        high[i] = nd.gaussian_filter(total / np.sqrt(0.64 + norm * norm), 0.55)
        dep = depth(i, 4, 6)
        field = ((1 + dep * angular[i]) * local + w * detail) / np.maximum(1, norm)
        line = old[i]
        weight = np.clip((line - 1) / 2, 0, 1)
        field = np.maximum(field * weight * weight * (3 - 2 * weight), -line / 2.5)
        smooth = nd.gaussian_filter(field, 8, mode='constant')
        change = (c0 + (c2 - c0) * dep) * smooth + (c1 + (c3 - c1) * dep) * (field - smooth)
        first[i] = np.maximum(line + change, 0) - line
        gate = np.clip(blur(excess[i], 6.0) / (m['q95'] * 0.36), 0, 1)
        gate = gate * gate * (3 - 2 * gate)
        mapped = a / np.sqrt(0.64 + b * b) * gate
        level = np.interp(np.arange(a0[0], a1[0]), tracks[:, i, 0], PAGES).astype('f4')[:, None]
        (w1, w2, _) = response(level)
        broad[i] = (m['gain'][i] * (w1 * blur(mapped, 0.85) + w2 * blur(mapped, 2.65)))[inside]
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(place, range(600)))

        # Time filtering is along the full acquisition, never per cardiac phase.
        def fast_part(x, s):
            f = x.reshape(600, -1)

            def run(k):
                sl = f[:, k:k + 256]
                sl -= nd.gaussian_filter1d(sl, s, axis=0, mode='nearest')
            list(pool.map(run, range(0, f.shape[1], 256)))
        slow = first.copy()
        fast_part(first, 6.0)
        fast_part(raw, 3.5)
        fast_part(high, 4.5)

        # Finer bands share the original angular and basal/apical weights.
        def complete(i):
            dep = depth(i, 2, 6, False)
            dep = dep * dep * (3 - 2 * dep)
            a = 0.55 * (1 - dep) + 0.08 * dep
            b = 0.9 * (1 - dep) + 0.64 * dep
            revised = np.maximum(old[i] + (a * slow[i] + (b - a) * first[i]), 0) - old[i]
            apex = depth(i, 3, 6)
            apex = apex * apex * (3 - 2 * apex)
            gate = np.clip((old[i] - 1) / 1.2, 0, 1)
            gate *= gate * (3 - 2 * gate)
            h = high[i] * gate
            low = np.zeros_like(gate)
            low[legacy_box] = nd.gaussian_filter(raw[i][legacy_box], 3.0) * gate[legacy_box]
            bands = [h * (1 - apex), h * apex, h * np.cos(2 * angle[i:i + 1]), h * np.sin(2 * angle[i:i + 1])]
            thin = sum((np.float32(j) * v for (j, v) in zip(coeff[2:], bands)))
            residual = np.float32(coeff[0]) * revised + np.float32(coeff[1]) * low
            residual += 0.88 * thin + 0.9 * (thin - nd.gaussian_filter(thin, 1.2))
            residual = 1.35 * np.tanh(residual / 1.35)
            transfer = np.maximum(old[i] + residual, 0) - old[i]
            detail = np.maximum(dyn[i] + np.float32(0.78) * transfer, 0) - dyn[i]
            level = np.interp(y[:, 0], tracks[:, i, 0], PAGES).astype('f4')[:, None]
            first[i].fill(0)
            first[i][legacy_box] = (response(level)[2] * detail)[legacy_box]
        list(pool.map(complete, range(600)))
    return (target, broad, first[target].copy())


def residual(z, dynamic, legacy, path, model, bank):
    """Recreate E support/gain before applying the independent H scalar."""
    # Preserve the 44-pixel halo used for the reference replay.
    start = np.maximum(z["roi_start"] - 44, 0)
    end = np.minimum(z["roi_stop"] + 44, dynamic.shape[1:])
    box = (slice(None),) + crop(start, end)
    _, broad, detail = _transfer(z, dynamic[box], legacy[box], path, start, model, bank)
    roi = (slice(None),) + crop(z["roi_start"], z["roi_stop"])
    baseline = dynamic[roi]
    delta = np.maximum(baseline + (broad + detail), 0) - baseline
    delta *= path / z["row_den"][:, :, None]
    delta *= np.float32(z["scale_e"])
    delta = np.maximum(baseline + delta, 0) - baseline
    if not np.isfinite(delta).all() or np.any(delta[path == 0] != 0):
        raise ValueError("Invalid H residual or response outside enhanced support")
    energy = np.sum(delta * delta, axis=(1, 2), dtype="f8")
    err = float(np.max(abs(energy / z["delta_energy"] - 1)))
    if not np.isfinite(err) or err >= 1e-5:
        raise ValueError(f"H base projection differs from the fitted sequence (energy error {err:.6g})")
    return roi, delta, err
