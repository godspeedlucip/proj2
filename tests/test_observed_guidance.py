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


def test_frozen_fine_guidance_uses_only_observed_images_and_exact_strengths():
    from rstar_marvel.observed_guidance import frozen_fine_guidance
    class Constant(torch.nn.Module):
        def __init__(self,d):super().__init__();self.d=d;self.calls=[]
        def forward(self,p,s,st,sp,ids,co,*,motion):
            self.calls.append((tuple(ids),motion))
            return p[ids]+self.d,{}
    p=torch.ones(5,2,3,4);s=p+.1;st=p.mean(0);sp=torch.ones(3);co=torch.zeros(3,*st.shape)
    a,b=Constant(.2),Constant(.4)
    g=frozen_fine_guidance([a,b],[True,False],[.125,.25],p,s,st,sp,co,target_batch=2)
    torch.testing.assert_close(g,torch.full_like(p,.125))
    assert a.calls==[((0,1),True),((2,3),True),((4,),True)]
    assert b.calls==[((0,1),False),((2,3),False),((4,),False)]
    with pytest.raises(ValueError):frozen_fine_guidance([a,b],[True,False],[.1,-.1],p,s,st,sp,co)
    with pytest.raises(ValueError):frozen_fine_guidance([a],[True],[.1,.2],p,s,st,sp,co)


def test_guide_hashes_must_resolve_to_nonzero_locked_components():
    from rstar_marvel.observed_guidance import check_fine_guidance_sources
    g=[{'checkpoint_sha256':'c','fine_reference_sha256':['a','b'],'aniso_checkpoint_sha256':'x','aniso_reference_sha256':['y']}]
    check_fine_guidance_sources(g,['current','a','b'],[.5,.2,.3],['x','y'],[.3,.7])
    for fine,fw,aniso,aw in [(['current','a'],[.5,.5],['x','y'],[.3,.7]),(['current','a','b'],[.5,.5,0],['x','y'],[.3,.7]),(['current','a','b'],[.5,.2,.3],['x'],[1]),(['current','a','b'],[.5,.2,.3],['x','y'],[1,0])]:
        with pytest.raises(ValueError):check_fine_guidance_sources(g,fine,fw,aniso,aw)
