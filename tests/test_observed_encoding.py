import numpy as np
import h5py
import pytest
from rstar_marvel.observed_encoding import encode_image_half


def test_half_cache_rounds_power_of_two_boundaries_before_hdf5(tmp_path):
    source=np.array([.24998456,.49997336,.99992412,1.99954331,-.4999469,0.,.123456],dtype=np.float32)
    expected=source.astype(np.float16);q=encode_image_half(source)
    assert q.dtype==np.float16
    np.testing.assert_array_equal(q,expected)
    with h5py.File(tmp_path/'cache.h5','w') as f:
        d=f.create_dataset('x',shape=q.shape,dtype=np.float16);d[:]=q
        np.testing.assert_array_equal(d[:],expected)
    assert q[0]==.25 and q[1]==.5 and q[2]==1. and q[3]==2.
    with pytest.raises(ValueError):encode_image_half(np.array([np.inf],np.float32))
    with pytest.raises(ValueError):encode_image_half(np.array([1e6],np.float32))


def test_corrected_aniso_and_expanded_writers_preserve_explicit_half(tmp_path):
    from types import SimpleNamespace
    from rstar_marvel.observed_aniso import pack_aniso_bank,pool_aniso,pooled_aniso_target
    from rstar_marvel.observed_sampling import write_expanded_bank
    from rstar_marvel.observed_encoding import HALF_ENCODING
    shape=(4,4,4);p=np.full((2,*shape),.999924123,np.float32);s=np.full_like(p,1.9995433);st=np.full(shape,.49997336,np.float32);target=np.full_like(p,.0205);valid=np.ones_like(p,dtype=bool)
    arrays=dict(parent=p,sparse=s,static=st,target=target,valid=valid)
    report=dict(parent_sha256='p',calibration_sha256='c',metrics={'mse':1e-6});prov=dict(checkpoint_sha256='p',calibration_sha256='c')
    scan=SimpleNamespace(cid='case',split='train',shape=shape,phases=(1,2),spacing=np.ones(3,np.float32),fixed=[(0,0,0)],report=report,full_arrays=lambda:arrays)
    ab=pack_aniso_bank(scan,tmp_path/'aniso.h5',prov,minimum_free=0,arrays=arrays);assert ab.meta['encoding']==HALF_ENCODING
    with h5py.File(ab.path,'r') as f:
        np.testing.assert_array_equal(f['parent'][0],pool_aniso(p[0]).astype(np.float16));np.testing.assert_array_equal(f['sparse'][0],pool_aniso(s[0]).astype(np.float16));assert f['parent'][0,0,0,0]==1. and f['sparse'][0,0,0,0]==2.
    old=SimpleNamespace(cid='case',split='train');b=write_expanded_bank(scan,[(0,0,0)],tmp_path/'expanded.h5',prov,old,seed=1,minimum_free=0,arrays=arrays);assert b.recipe['encoding']==HALF_ENCODING
    with h5py.File(b.path,'r') as f:
        np.testing.assert_array_equal(f['parent'][0],p.astype(np.float16));np.testing.assert_array_equal(f['sparse'][0],s.astype(np.float16));np.testing.assert_array_equal(f['target'][0],(target/.02).astype(np.float16));np.testing.assert_array_equal(f['static'][0],st.astype(np.float16))
