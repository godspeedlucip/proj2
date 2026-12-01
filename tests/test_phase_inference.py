import numpy as np
import torch

from rstar_marvel.phase_inference_v2 import tile_origins, predict_volume_v2

class NoChange:
    def eval(self): return self
    def __call__(self,parent,sparse,static,raw,parts,fractions,spacing,coeffs,t,coords,**kwargs):
        pred=parent[t]
        return pred,{'dynamic':static,'support':torch.ones_like(static,dtype=torch.bool)}

def test_full_grid_exact_identity_and_tile_coverage():
    shape=(9,13,15); t=10
    rng=np.random.default_rng(2)
    p=rng.normal(size=(t,*shape)).astype(np.float32)
    z=np.zeros(shape,np.float32)
    arrays={'parent':p,'sparse':p,'static':z,'raw':z,'parts':p}
    pred,stats=predict_volume_v2(NoChange(),arrays,np.ones(t,np.float32)/t,np.ones(3,np.float32),(.9,.002),
        core=(4,6,8),halo=(2,2,2),overlap=(0,2,2),device='cpu',amp=False)
    np.testing.assert_array_equal(pred,p)
    assert stats['coverage']==1.
    assert stats['tiles']>1

def test_full_grid_api_rejects_ground_truth_inputs():
    import pytest
    shape=(4,6,8); t=2
    p=np.zeros((t,*shape),np.float32); z=np.zeros(shape,np.float32)
    arrays={'parent':p,'sparse':p,'static':z,'raw':z,'parts':p,'target':p}
    with pytest.raises(ValueError,match='observed'):
        predict_volume_v2(NoChange(),arrays,np.ones(t,np.float32)/t,np.ones(3,np.float32),(1.,0.),
                          core=shape,halo=(0,0,0),device='cpu',amp=False)
