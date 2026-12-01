import numpy as np
import pytest
import torch

from rstar_marvel.case import ViewTable
from rstar_marvel.host import validate_parent
from rstar_marvel.official import InputProtocol


def test_marvel_input_uses_short_scan_fdk_and_acquisition_order():
    fdk = torch.full((2, 3, 4), 8.)
    spar = torch.arange(12.).view(12, 1, 1, 1).expand(-1, 2, 3, 4)
    result = InputProtocol(4., 3.).pack(fdk, spar)
    assert result.shape == (1, 2, 12, 2, 3, 4)
    torch.testing.assert_close(result[0, 0], torch.ones_like(spar) * 2)
    torch.testing.assert_close(result[0, 1], spar * .75)


@pytest.mark.parametrize("ids,times,angles", [
    (["x", "x"], [0, 1], [0, .1]),
    (["x", "y"], [1, 0], [0, .1]),
    (["x", "y"], [0, 1], [0, 0]),
    (["x", "y"], [0, 1], [0, np.nan]),
])
def test_rejects_duplicate_and_inconsistent_views(ids, times, angles):
    with pytest.raises(ValueError):
        ViewTable(ids, times, angles, [1, 2])


@pytest.mark.parametrize("data,message", [
    ({"stage": 1}, "Stage II"),
    ({"stage": 2}, "PIDA"),
    ({"stage": 2, "pida_da": {"enabled": True, "fusion": "unknown"}}, "fusion"),
    ({"stage": 2, "pida_da": {"enabled": True, "fusion": "concat"}}, "STAM"),
])
def test_parent_rejects_wrong_architecture(data, message):
    with pytest.raises(ValueError, match=message):
        validate_parent(data)


def test_cached_case_accepts_all_eleven_actual_phases(tmp_path):
    import json
    from rstar_marvel.bridge import Grid
    from rstar_marvel.cache import CachedCase
    from dataclasses import asdict
    grid = Grid.diagonal((2, 3, 4), (1., 1., 1.))
    metadata = dict(schema_version=1, phases=list(range(1,12)), case_id='t11', animal_id='pig',
                    grid=asdict(grid), calibration={}, intensity_domain='mu')
    (tmp_path / 'cache.json').write_text(json.dumps(metadata))
    np.save(tmp_path/'sparse_fdk.npy', np.ones((11, *grid.shape), dtype=np.float32))
    case = CachedCase(tmp_path)
    assert case.phases == tuple(range(1,12))
    assert case.sparse_fdk.shape == (11,*grid.shape)
