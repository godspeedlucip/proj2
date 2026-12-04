from dataclasses import fields, replace
from pathlib import Path
import hashlib
import json
import random

import numpy as np
import torch

from ..contracts import Batch, SampleMeta, SOURCE_KINDS, validate_batch


def validate_subject_splits(records: list[SampleMeta]) -> None:
    seen = {}
    for m in records:
        if not m.subject_id: raise ValueError(f"{m.sample_id}: missing subject_id")
        if m.subject_id in seen and seen[m.subject_id] != m.split:
            raise ValueError(f"subject {m.subject_id} leaks across splits")
        seen[m.subject_id] = m.split


def collate_samples(samples: list) -> Batch:
    values = {}
    for name in ('spar', 'fdk', 'target', 'coronary_mask', 'valid_mask'):
        a = [s.get(name) for s in samples]
        if any(v is None for v in a):
            if not all(v is None for v in a): raise ValueError(f"mixed missing {name} in batch")
            values[name] = None
        else: values[name] = torch.stack(a)
    return Batch(**values, meta=[s['meta'] for s in samples])


class CachedDataset:
    def __init__(self, manifest: Path, *, k: int, purpose: str, require_roi: bool, split: str | None = None):
        self.manifest = Path(manifest).resolve()
        self.k, self.purpose, self.require_roi = k, purpose, require_roi
        rows = [json.loads(line) for line in self.manifest.read_text(encoding='utf-8').splitlines() if line.strip()]
        names = {f.name for f in fields(SampleMeta)}
        all_records = []
        for row in rows:
            if row.get('record_type') == 'pig_inventory': raise ValueError("inventory is not a SPAR training manifest")
            if set(row) - names: raise ValueError(f"unknown manifest fields: {set(row)-names}")
            m = SampleMeta(**row)
            if m.k != k or m.source_kind not in SOURCE_KINDS or m.axis_order != 'ZYX':
                raise ValueError(f"{m.sample_id}: invalid K/source_kind/axis_order")
            if not m.array_path: raise ValueError(f"{m.sample_id}: array_path required")
            if m.spacing_xyz is not None and (len(m.spacing_xyz) != 3 or not np.isfinite(m.spacing_xyz).all() or min(m.spacing_xyz) <= 0):
                raise ValueError(f"{m.sample_id}: invalid spacing")
            if m.affine is not None:
                a = np.asarray(m.affine)
                if a.shape != (4, 4) or not np.isfinite(a).all() or abs(np.linalg.det(a[:3, :3])) < 1e-12:
                    raise ValueError(f"{m.sample_id}: invalid affine")
            all_records.append(m)
        validate_subject_splits(all_records)
        if len({m.sample_id for m in all_records}) != len(all_records): raise ValueError("duplicate sample_id")
        self.records = [m for m in all_records if split is None or m.split == split]
        if not self.records: raise ValueError(f"empty dataset for split {split}")
        self._index = {m.sample_id: i for i, m in enumerate(self.records)}
        self._eligible = {}

    def __len__(self): return len(self.records)

    def array_path(self, meta):
        p = Path(meta.array_path)
        return p if p.is_absolute() else self.manifest.parent / p

    def __getitem__(self, index):
        m = self.records[index]
        with np.load(self.array_path(m), allow_pickle=False) as arrays:
            if 'spar' not in arrays or 'fdk' not in arrays:
                raise ValueError(f"{m.sample_id}: missing SPAR/FDK")
            item = {name: torch.from_numpy(np.array(arrays[name], dtype=np.float32, copy=True))
                    for name in ('spar', 'fdk', 'target', 'coronary_mask', 'valid_mask', 'oracle_displacement') if name in arrays}
        if 'valid_mask' not in item: item['valid_mask'] = torch.ones_like(item['fdk'])
        item['meta'] = m
        validate_batch(collate_samples([item]), k=self.k, purpose=self.purpose, require_roi=self.require_roi)
        self._eligible[m.sample_id] = torch.where(item['valid_mask'].sum((0, 2, 3)) > 0)[0].tolist()
        return item

    def by_id(self, sample_id): return self[self._index[sample_id]]

    def eligible_slices(self, sample_id):
        if sample_id not in self._eligible: self.by_id(sample_id)
        return self._eligible[sample_id]

    def fingerprint(self):
        digest = hashlib.sha256(self.manifest.read_bytes())
        for m in self.records:
            digest.update(m.sample_id.encode())
            with self.array_path(m).open('rb') as stream:
                for chunk in iter(lambda: stream.read(1024*1024), b''): digest.update(chunk)
        return digest.hexdigest()


def sample_plan(dataset: CachedDataset, *, stage: int, epoch: int, seed: int, training: bool) -> list:
    rng = random.Random(seed+epoch if training else seed)
    ids = sorted(dataset._index)
    if training: rng.shuffle(ids)
    return [(sid, rng.choice(dataset.eligible_slices(sid)) if training else dataset.eligible_slices(sid)[len(dataset.eligible_slices(sid))//2])
            if stage == 1 else (sid, None) for sid in ids]


def slice_batch(batch: Batch, z_indices: list[int]) -> Batch:
    if len(z_indices) != batch.spar.shape[0]: raise ValueError("one z index required per sample")
    updates = {}
    for name in ('spar', 'fdk', 'target', 'coronary_mask', 'valid_mask'):
        value = getattr(batch, name)
        updates[name] = None if value is None else torch.cat([value[i:i+1, :, z:z+1] for i, z in enumerate(z_indices)])
    return replace(batch, **updates)
