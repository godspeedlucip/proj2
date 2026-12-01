import numpy as np
import torch
import pytest
from rstar_marvel.observed_aniso import pool_aniso,pooled_aniso_target,upsample_aniso,sample_aniso_correction,aniso_coordinates,predict_aniso_grid
from rstar_marvel.observed_coarse import CoarseObservedRefiner


def test_aniso_weighted_pool_and_edges():
    x=np.arange(5*7*9,dtype=np.float32).reshape(5,7,9);y=x+.5;v=np.ones_like(x,dtype=bool);v[0]=False
    p,r,w=pooled_aniso_target(x,y,v)
    assert p.shape==r.shape==w.shape==(2,4,5)
    np.testing.assert_allclose(p,pool_aniso(x));np.testing.assert_allclose(r[w>0],.5)
    assert np.all((w>=0)&(w<=16));assert aniso_coordinates(x.shape).shape==(3,*p.shape)


def test_aniso_sample_matches_dense_trilinear():
    x=torch.rand(2,4,5,6);shape=(15,9,11);o=(3,2,4);core=(6,5,7)
    ref=torch.stack([upsample_aniso(d,shape) for d in x])[:,3:9,2:7,4:11]
    torch.testing.assert_close(sample_aniso_correction(x,o,core),ref,atol=1e-6,rtol=1e-5)


def test_aniso_z_context_preserves_exact_identity():
    p=torch.rand(3,7,9,11);s=p+.1;prior=p.mean(0);coords=torch.zeros(3,*prior.shape)
    model=CoarseObservedRefiner(width=8,architecture='dense_temporal')
    d=predict_aniso_grid(model,dict(parent=p,sparse=s,static=prior,coords=coords),target_batch=2,core_z=3,halo_z=1,amp=False)
    torch.testing.assert_close(d,torch.zeros_like(p),atol=0,rtol=0)
    with pytest.raises(ValueError):predict_aniso_grid(model,dict(parent=p,sparse=s,static=prior,coords=coords,target=p))
