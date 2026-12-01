import numpy as np
import pytest
from rstar_marvel.heart_data import choose_regions


def test_random_patch_bank_uses_distinct_valid_crops():
    mask = np.zeros((11, 32, 48, 48), dtype=np.uint8)
    mask[:, 4:28, 8:40, 8:40] = 1
    a = choose_regions(mask, (8, 16, 16), 4, 2026, 'scan')
    assert len(set(a)) == 4
    assert a == choose_regions(mask, (8, 16, 16), 4, 2026, 'scan')
    assert a != choose_regions(mask, (8, 16, 16), 4, 2026, 'other_scan')
    for origin in a:
        region = tuple(slice(s,s+k) for s,k in zip(origin,(8,16,16)))
        assert mask[(slice(None), *region)].mean() >= .5
    with pytest.raises(ValueError, match='valid crops'):
        choose_regions(mask*0, (8,16,16), 4, 2026, 'empty')


def test_tigre_backprojection_accepts_window_group_tuple(monkeypatch):
    import importlib
    from rstar_marvel.tigre_fdk import TigreFDK, WeightedScan
    mod = importlib.import_module('tigre.utilities.Atb')
    monkeypatch.setattr(mod,'Atb', lambda projections, geometry, angles, kind: projections.sum(0))
    backend = object.__new__(TigreFDK)
    backend.geometry=None;backend.mask=None
    values=np.arange(5*2*3,dtype=np.float32).reshape(5,2,3)
    weighted=WeightedScan(values,np.arange(5,dtype=np.float32))
    np.testing.assert_array_equal(backend.backproject(weighted,(1,2,3)),values[[1,2,3]].sum(0))


def test_cached_case_can_keep_exact_arrays_in_process_memory(tmp_path):
    import json
    from dataclasses import asdict
    from rstar_marvel.bridge import Grid
    from rstar_marvel.cache import CachedCase
    grid=Grid.diagonal((2,3,4),(1.,1.,1.))
    meta=dict(schema_version=1,phases=list(range(1,11)),case_id='test',animal_id='pig',grid=asdict(grid),calibration={},intensity_domain='mu')
    (tmp_path/'cache.json').write_text(json.dumps(meta))
    data=np.arange(24,dtype=np.float32).reshape(grid.shape)
    np.save(tmp_path/'full_fdk.npy',data)
    case=CachedCase(tmp_path,cache_arrays=True)
    first=case.full_fdk
    assert first is case.full_fdk
    assert not isinstance(first,np.memmap)
    np.testing.assert_array_equal(first,data)
