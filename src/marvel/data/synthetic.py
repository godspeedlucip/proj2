"""Contract fixtures, not a CT forward projection simulation."""
from dataclasses import asdict
from pathlib import Path
import json

import numpy as np

from ..contracts import SampleMeta


def make_synthetic_dataset(output_dir: Path, *, seed: int = 42, k: int = 12,
                           shape: tuple[int, int, int] = (16, 32, 32), motion: str = '3d') -> Path:
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()): raise FileExistsError(output_dir)
    if motion not in {'2d', '3d'} or k < 1 or len(shape) != 3 or min(shape) < 7:
        raise ValueError("synthetic requires k>=1, shape>=7 on each axis and 2d/3d motion")
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    zz, yy, xx = np.meshgrid(*(np.linspace(-1, 1, n, dtype=np.float32) for n in shape), indexing='ij')
    records = []
    for split in ('train', 'val', 'test'):
        for kind in ('zero', 'translation'):
            sid = f'synthetic_{split}_{kind}'
            phase = rng.uniform(-1, 1)
            image = (np.exp(-5*(xx**2+yy**2+zz**2)) + 0.15*np.sin(5*xx+phase)*np.cos(4*yy) + 0.1*zz + 0.3).astype(np.float32)
            weights = rng.uniform(0.5, 1.5, k).astype(np.float32); weights /= weights.sum()
            shifts = rng.integers(-2, 3, (k, 3))
            shifts[:, 2] = rng.integers(-1, 2, k) if motion == '3d' else 0
            if kind == 'zero': shifts[:] = 0
            spar = np.empty((k, *shape), np.float32)
            oracle = np.empty((k, 3, *shape), np.float32)
            for i, (dx, dy, dz) in enumerate(shifts):
                # Source at q is target(q-shift); correct pull displacement is +shift.
                iz = np.clip(np.arange(shape[0])-dz, 0, shape[0]-1)
                iy = np.clip(np.arange(shape[1])-dy, 0, shape[1]-1)
                ix = np.clip(np.arange(shape[2])-dx, 0, shape[2]-1)
                spar[i] = weights[i]*image[np.ix_(iz, iy, ix)]
                oracle[i] = shifts[i, :, None, None, None]
            margin = np.abs(shifts).max(0)[::-1] + 1
            valid = np.zeros(shape, np.float32)
            valid[tuple(slice(int(m), n-int(m)) for m, n in zip(margin, shape))] = 1
            roi = ((xx*xx+yy*yy+zz*zz) < 0.4).astype(np.float32)
            path = output_dir / f'{sid}.npz'
            np.savez_compressed(path, spar=spar, fdk=spar.sum(0, keepdims=True), target=image[None],
                                coronary_mask=roi[None], valid_mask=valid[None], oracle_displacement=oracle)
            m = SampleMeta(sid, sid, acquisition_id=sid, split=split, k=k, array_path=path.name,
                           spacing_xyz=[1, 1, 1], affine=np.eye(4).tolist(), spatial_unit='synthetic_voxel',
                           intensity_unit='synthetic', intensity_scale=1,
                           extra={'motion': motion, 'kind': kind, 'roi_semantics': 'synthetic_sphere'})
            records.append(asdict(m))
    manifest = output_dir/'manifest.jsonl'
    manifest.write_text(''.join(json.dumps(m)+'\n' for m in records), encoding='utf-8')
    return manifest
