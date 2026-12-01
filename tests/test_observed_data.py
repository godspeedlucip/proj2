import json
import h5py
import numpy as np
import pytest
from rstar_marvel.observed_data import ObservedScan, write_observed_bank, ObservedBank

def test_parent_only_fixture_no_par_required(tmp_path):
    source=tmp_path/'source'; cache=tmp_path/'parent'; cache.mkdir()
    case='case'; d=source/'cases'/case;d.mkdir(parents=True)
    shape=(4,8,9); t=3
    arr=np.arange(t*np.prod(shape),dtype=np.float32).reshape(t,*shape)/10000
    with h5py.File(d/'paired.h5','w') as f:
        f.attrs['metadata_json']=json.dumps({'phase_labels':[1,2,3],'output_spacing_zyx_mm':[.4,.5,.5]})
        f['cbct']=arr;f['target']=arr+.002;f['prior']=arr.mean(0);f['valid_mask']=np.ones_like(arr,dtype=bool)
    with h5py.File(cache/f'{case}.h5','w') as f:
        f.attrs.update(case_id=case,split='train',parent_sha256='p',calibration_sha256='c',normalization_scale=.02)
        f['parent']=arr/.02
    (cache/f'{case}.json').write_text(json.dumps({'case':case,'split':'train','parent_sha256':'p','calibration_sha256':'c','metrics':{'mse':1e-6}}))
    s=ObservedScan(case,'train',cache,source=source)
    sample=s.read((0,0,0))
    assert set(sample)=={'parent','sparse','static','target','valid','spacing','coords','center','origin'}
    np.testing.assert_allclose(sample['parent'],arr/.02)
    path=tmp_path/'bank.h5'
    s._resident[(0,0,0)]=sample
    write_observed_bank(s,[(0,0,0)],path)
    with h5py.File(path) as f:
        assert set(f)=={'parent','sparse','static','target','valid','origins'}
    bank=ObservedBank(path,{'checkpoint_sha256':'p','calibration_sha256':'c'})
    q=bank.resident((0,0,0))
    np.testing.assert_array_equal(q['target'],sample['target'])
    assert set(q)==set(sample)
    with pytest.raises(ValueError):ObservedBank(path,{'checkpoint_sha256':'different','calibration_sha256':'c'})

def test_training_flip_preserves_physical_roi():
    import torch
    from rstar_marvel.observed_data import flip_observed_xy
    shape=(5,7,9);a=torch.arange(2*np.prod(shape)).reshape(2,*shape)
    center=(slice(0,3),slice(1,5),slice(2,8))
    s={'parent':a,'sparse':a+10,'target':a+20,'valid':torch.ones_like(a,dtype=torch.bool),
       'static':a[0],'coords':torch.zeros(3,*shape),'spacing':torch.ones(3),'center':center,'origin':(0,0,0)}
    out=flip_observed_xy(s,(True,True))
    expected=s['parent'][(slice(None),*center)].flip(-1,-2)
    torch.testing.assert_close(out['parent'][(slice(None),*out['center'])],expected)
    torch.testing.assert_close(out['target']-out['parent'],torch.full_like(a,20))
    assert out['spacing'] is s['spacing']


def test_observed_scan_weight_power_can_equalize_hard_scans():
    from rstar_marvel.observed_data import observed_scan_loss_weights
    baseline={'easy':1.,'typical':2.,'hard':4.}
    assert observed_scan_loss_weights(baseline)=={'easy':2.,'typical':1.,'hard':.5}
    assert observed_scan_loss_weights(baseline,power=0.)==dict.fromkeys(baseline,1.)
    assert observed_scan_loss_weights(baseline,power=.5)['hard']==pytest.approx(np.sqrt(.5))
    with pytest.raises(ValueError):observed_scan_loss_weights(baseline,power=-1.)
