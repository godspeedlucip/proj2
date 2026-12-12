"""Apply CSV-defined external metal crops on source CT arrays before HU-to-mu."""
from __future__ import annotations

import csv
from functools import lru_cache
import hashlib
import json
from pathlib import Path, PurePosixPath

import numpy as np


def _source_key(path):
    # Distinguish rounds, acquisition orientations, individual subjects and phases.
    path = PurePosixPath(str(path).replace("\\", "/"))
    return "/".join(path.parts[-6:]).casefold()


@lru_cache(maxsize=24)
def _read_manifest(path, mtime_ns, bytes_on_disk):
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        result = {}
        for row in reader:
            key = _source_key(row['source_relative_to_repo'])
            if key in result:
                raise ValueError(f'Duplicate source CT entry in {path}: {key}')
            result[key] = row
    return result


def crop_signature(path):
    """Record the settings content in the existing reconstruction sidecar."""
    path = Path(path)
    return {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def apply_external_metal_crop(hu, source, crop_csv):
    """Apply the crop for this phase in memory and fail closed on mismatched inputs."""
    if not crop_csv:
        return hu
    source = Path(source)
    manifest = Path(crop_csv)
    stat = manifest.stat()
    rows = _read_manifest(manifest, stat.st_mtime_ns, stat.st_size)
    row = rows.get(_source_key(source.resolve()))
    if row is None:
        raise ValueError(f'External-metal crop CSV {manifest} has no row for {source}')
    if tuple(json.loads(row['shape_zyx'])) != hu.shape or int(row['source_bytes']) != source.stat().st_size:
        raise ValueError(f'Source CT no longer matches its external-metal crop: {source}')
    fill = float(row['fill_hu'])
    if fill != -1000:
        raise ValueError(f'Air fill must be -1000 HU in {manifest}: {source}')
    count = int(row['crop_voxels'])
    indices_file = row['crop_indices_file']
    if count == 0 and not indices_file:
        return hu
    if count < 1 or not indices_file:
        raise ValueError(f'Incomplete external-metal crop: {source}')
    indices_path = (manifest.parent / indices_file).resolve()
    if not indices_path.is_relative_to(manifest.parent.resolve()):
        raise ValueError(f'Crop index file must be under its CSV directory: {indices_path}')
    with np.load(indices_path, allow_pickle=False) as artifact:
        indices = artifact['indices']
        if (indices.dtype != np.uint32 or indices.shape != (count,)
                or indices[-1] >= hu.size or np.any(indices[1:] <= indices[:-1])):
            raise ValueError(f'Invalid external-metal crop index set: {indices_path}')
        if not hu.flags.writeable:
            hu = hu.copy(order='K')
        hu.flat[indices] = fill
    return hu
