"""Identify and air-fill localized external hardware on native ZYX CT grids."""
from __future__ import annotations

import numpy as np

AIR_HU = -1000
METAL_HU = 2200


def _kernel(mm, spacing):
    import cv2
    dy, dx = spacing
    radii = [max(1, round(mm / s)) for s in (dx, dy)]
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, tuple(2*r+1 for r in radii))


def _protected_body(section, opening, closing, margin, area_pixels):
    import cv2
    # Moderate-HU tissue is a reliable seed for the body, including detached limbs.
    # The closed external silhouettes also protect lungs, bone, and implanted metal.
    tissue = ((section >= -480) & (section <= 650)).astype(np.uint8)
    tissue = cv2.morphologyEx(tissue, cv2.MORPH_CLOSE, closing)
    tissue = cv2.morphologyEx(tissue, cv2.MORPH_OPEN, opening)
    contours, _ = cv2.findContours(tissue, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    keep = [p for p in contours if cv2.contourArea(p) >= area_pixels]
    body = np.zeros_like(tissue)
    if keep:
        cv2.drawContours(body, keep, -1, 1, thickness=cv2.FILLED)
    return cv2.dilate(body, margin)


def find_external_metal(volume, spacing):
    """Return sorted flat native-grid indices and auditable detection statistics."""
    import cv2
    cv2.setNumThreads(1)
    if volume.flags.c_contiguous:
        v = volume
    else:
        v = np.empty(volume.shape, dtype=volume.dtype)
        for z0 in range(0, volume.shape[0], 32):
            for y0 in range(0, volume.shape[1], 128):
                block = np.s_[z0:z0+32, y0:y0+128]
                v[block] = volume[block]
    dz, dy, dx = (float(s) for s in spacing)
    if v.ndim != 3 or not np.isfinite([dz, dy, dx]).all() or min(dz,dy,dx) <= 0:
        raise ValueError('Expected a 3-D source CT and positive ZYX voxel spacing')
    opening, closing, margin, crop = (_kernel(mm, (dy, dx)) for mm in (3.5, 1.5, 1.4, 3.4))
    support = np.ones((3, 3), dtype=np.uint8)
    blank = np.zeros(v.shape[1:], dtype=np.uint8)
    candidate_z = np.flatnonzero(v.max(axis=(1,2)) >= METAL_HU)
    protect, exterior = {}, {}
    area_pixels = 88.0 / (dy*dx)

    def body(z):
        if z not in protect:
            protect[z] = _protected_body(v[z], opening, closing, margin, area_pixels)
        return protect[z]

    for z in candidate_z.tolist():
        b = body(z)
        if not b.any():
            continue
        s = ((v[z] >= METAL_HU) & (b == 0)).astype(np.uint8)
        if s.any():
            exterior[z] = s

    supported = {}
    for z, s in exterior.items():
        nearby = sum(exterior.get(j, blank) for j in (z-1,z,z+1))
        count = cv2.filter2D(nearby, -1, support, borderType=cv2.BORDER_CONSTANT)
        keep = (s & (count >= 4)).astype(np.uint8)
        if keep.any():
            supported[z] = keep

    dilated = {z: cv2.dilate(pixels, crop) for z, pixels in supported.items()}
    nz = max(1, round(.75/dz))
    indices, masks, boxes = [], [], []
    for z in sorted({j for z in supported for j in range(max(0,z-nz), min(len(v),z+nz+1))}):
        zone = np.bitwise_or.reduce([dilated.get(j, blank) for j in range(z-nz,z+nz+1)])
        protected = body(z)
        if not protected.any():
            continue
        change = (zone != 0) & (protected == 0) & (v[z] > AIR_HU)
        pixels = np.flatnonzero(change)
        if pixels.size:
            indices.append(pixels.astype(np.uint32) + z*v.shape[1]*v.shape[2])
            y, x = np.unravel_index(pixels, v.shape[1:])
            boxes.append((z, z+1, int(y.min()), int(y.max()+1), int(x.min()), int(x.max()+1)))
            outside_hu = v[z][change]
            seeds = int(np.count_nonzero(outside_hu >= METAL_HU))
            masks.append((z, seeds, int(outside_hu.max())))

    flat = np.concatenate(indices).astype(np.uint32, copy=False) if indices else np.empty(0, np.uint32)
    stats = {'changed_voxels': int(len(flat)),
             'removed_metal_seed_voxels': sum(row[1] for row in masks),
             'exterior_peak_hu': max((row[2] for row in masks), default=None),
             'crop_slices': len(boxes),
             'bbox_zyx': ([min(b[0] for b in boxes),max(b[1] for b in boxes),
                           min(b[2] for b in boxes),max(b[3] for b in boxes),
                           min(b[4] for b in boxes),max(b[5] for b in boxes)] if boxes else []),
             'example_z': (max(masks, key=lambda row: (row[1], row[2]))[0] if masks else None)}
    return flat, stats


def apply_crop(volume, flat_indices, fill_hu=AIR_HU):
    """Apply native-grid flat indices in place, preserving the input's memory order."""
    volume.flat[flat_indices] = fill_hu
    return volume
