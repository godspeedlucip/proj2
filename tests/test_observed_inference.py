import numpy as np
import pytest
from rstar_marvel.observed_refiner import ObservedMotionRefiner
from rstar_marvel.observed_inference import predict_observed_volume

def test_observed_full_inference_identity_and_strict_inputs():
    model=ObservedMotionRefiner(width=8,motion_width=4)
    p=np.random.default_rng(0).normal(1,.05,(3,8,12,12)).astype('float32')
    arrays={'parent':p,'sparse':p.copy(),'static':p.mean(0)}
    got,stats=predict_observed_volume(model,arrays,np.array([.4,.5,.5]),core=(6,8,8),halo=(1,2,2),
                overlap=(2,2,2),device='cpu',amp=False,target_batch=2)
    np.testing.assert_array_equal(got,p)
    assert stats['coverage']==1.
    got_tta,stats_tta=predict_observed_volume(model,arrays,np.array([.4,.5,.5]),core=(6,8,8),halo=(1,2,2),
                overlap=(2,2,2),device='cpu',amp=False,target_batch=2,tta_xy=True)
    np.testing.assert_array_equal(got_tta,p)
    assert stats_tta['coverage']==1.
    with pytest.raises(ValueError):
        predict_observed_volume(model,{**arrays,'parts':p},np.ones(3),device='cpu',amp=False)

def test_observed_ensemble_averages_independent_residual_predictions():
    import torch
    from rstar_marvel.observed_inference import ObservedEnsemble
    class M(torch.nn.Module):
        def __init__(self,d):super().__init__();self.d=d
        def forward(self,p,s,st,sp,ids,co,motion=True):
            return p[ids]+self.d,{'support':torch.ones_like(p[ids],dtype=torch.bool)}
    p=torch.ones(3,5,6,7)
    m=ObservedEnsemble([M(.1),M(.3)],[True,True])
    pred,aux=m(p,p,p[0],torch.ones(3),[0,2],torch.zeros(3,5,6,7))
    torch.testing.assert_close(pred,p[[0,2]]+.2)
    assert aux['support'].all()

def test_observed_ensemble_weighted_residual():
    import torch
    from rstar_marvel.observed_inference import ObservedEnsemble
    class M(torch.nn.Module):
        def __init__(self,d):super().__init__();self.d=d
        def forward(self,p,s,st,sp,ids,co,motion=True):return p[ids]+self.d,{'support':torch.ones_like(p[ids],dtype=torch.bool)}
    p=torch.ones(3,5,6,7);m=ObservedEnsemble([M(.1),M(.3)],[True,True],[3,1])
    pred,_=m(p,p,p[0],torch.ones(3),[1],torch.zeros(3,5,6,7));torch.testing.assert_close(pred,p[[1]]+.15)

def test_shifted_context_taper_preserves_identity_and_full_coverage():
    import torch
    m=ObservedMotionRefiner(width=8,motion_width=4);p=np.random.default_rng(12).normal(1,.05,(3,9,14,15)).astype(np.float32);v={'parent':p,'sparse':p.copy(),'static':p.mean(0)}
    got,stats=predict_observed_volume(m,v,np.array([.4,.5,.5]),core=(5,8,8),halo=(1,2,2),device='cpu',amp=False,target_batch=2,shift_tta=True,taper_blend=True)
    np.testing.assert_array_equal(got,p);assert stats['coverage']==1 and stats['shift_tta'] and stats['taper_blend']
    with pytest.raises(ValueError):predict_observed_volume(m,v,np.ones(3),core=(5,8,8),overlap=(1,0,0),device='cpu',amp=False,shift_tta=True)
