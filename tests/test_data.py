import json
from dataclasses import replace

import numpy as np
import pytest
import torch


def test_synthetic_reproducible_and_oracle(tmp_path):
    from marvel.data.synthetic import make_synthetic_dataset
    from marvel.data.cached import CachedDataset, collate_samples, sample_plan, slice_batch
    from marvel.reconstruction.warp_sum import reconstruct
    a = make_synthetic_dataset(tmp_path/'a', k=4, shape=(8, 12, 12))
    b = make_synthetic_dataset(tmp_path/'b', k=4, shape=(8, 12, 12))
    ds = CachedDataset(a, k=4, purpose='train', require_roi=True)
    other = CachedDataset(b, k=4, purpose='train', require_roi=True)
    assert torch.equal(ds[0]['spar'], other[0]['spar'])
    for item in ds:
        batch = collate_samples([item])
        oracle = item['oracle_displacement'][None]
        recon = reconstruct(batch.spar, oracle)
        error = ((recon-batch.target)*batch.valid_mask).norm()/batch.target.norm()
        assert error < 1e-5
    plan = sample_plan(ds, stage=1, epoch=0, seed=42, training=True)
    assert plan == sample_plan(ds, stage=1, epoch=0, seed=42, training=True)
    for sid, zi in plan:
        cut = slice_batch(collate_samples([ds.by_id(sid)]), [zi])
        assert cut.spar.shape[-3] == 1 and cut.valid_mask.sum() > 0
    assert sample_plan(ds, stage=1, epoch=0, seed=42, training=False) == sample_plan(ds, stage=1, epoch=5, seed=42, training=False)
    with pytest.raises(FileExistsError): make_synthetic_dataset(tmp_path/'a')


def test_animal_split_and_candidate_manifest_rejected(tmp_path):
    from marvel.contracts import SampleMeta
    from marvel.data.cached import validate_subject_splits, CachedDataset
    m = SampleMeta('a', 'animal', split='train')
    with pytest.raises(ValueError, match='animal'): validate_subject_splits([m, replace(m, sample_id='b', split='test')])
    f = tmp_path/'candidate.jsonl'; f.write_text(json.dumps({'record_type':'pig_inventory','path':'ct.nii.gz'})+'\n')
    with pytest.raises(ValueError, match='inventory'): CachedDataset(f, k=12, purpose='train', require_roi=True)


@pytest.mark.parametrize('fault', ['source_kind', 'k', 'missing_roi', 'nonbinary', 'nan', 'missing_target'])
def test_invalid_cache_is_rejected(tmp_path, fault):
    from marvel.data.synthetic import make_synthetic_dataset
    from marvel.data.cached import CachedDataset
    f = make_synthetic_dataset(tmp_path/'data', k=4, shape=(8, 12, 12))
    rows = [json.loads(s) for s in f.read_text().splitlines()]
    if fault == 'source_kind': rows[0]['source_kind'] = 'regular_ct'
    if fault == 'k': rows[0]['k'] = 5
    f.write_text('\n'.join(json.dumps(r) for r in rows)+'\n')
    arr_path = f.parent / rows[0]['array_path']
    with np.load(arr_path) as a: arrays = {n:a[n].copy() for n in a.files}
    if fault == 'missing_roi': arrays.pop('coronary_mask')
    if fault == 'missing_target': arrays.pop('target')
    if fault == 'nonbinary': arrays['coronary_mask'].fill(0.5)
    if fault == 'nan': arrays['spar'].flat[0] = np.nan
    np.savez_compressed(arr_path, **arrays)
    with pytest.raises(ValueError):
        ds = CachedDataset(f, k=4, purpose='train', require_roi=True)
        ds[0]
