import torch
import pytest
from rstar_marvel.observed_guidance import compose_guided_prediction,guided_shared_target


def test_guided_composition_preserves_parent_and_scales_corrections():
    p=torch.rand(3,4,5,6);q=p+.1;c=torch.ones_like(p)*.2
    torch.testing.assert_close(compose_guided_prediction(p,q,c,.75,.5),p+.175)
    torch.testing.assert_close(compose_guided_prediction(p,p,c,.75,0.),p)
    with pytest.raises(ValueError):compose_guided_prediction(p,q,c[0],.75,.5)


def test_guided_shared_target_is_complementary_and_fixed_mask():
    p=torch.zeros(3,2,3,4);gt=torch.ones_like(p)*.3;c=torch.ones_like(p)*.2;v=torch.ones_like(p,dtype=torch.bool);v[:,0,0,0]=False
    r=guided_shared_target(gt,p,c,v,.75,.5)
    torch.testing.assert_close(r[1],torch.full_like(r[1],.2/.75));assert r[0,0,0]==0
