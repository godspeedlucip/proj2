import numpy as np
import torch
from rstar_marvel.observed_coarse import pool_blocks,pooled_observed_target,upsample_correction,CoarseObservedRefiner

def test_block_pool_edge_and_supervised_residual():
    parent=np.arange(5*7*9,dtype=np.float32).reshape(5,7,9)/100
    target=parent+.2;valid=np.ones_like(parent,dtype=bool);valid[0]=False
    p,y,w=pooled_observed_target(parent,target,valid,4)
    assert p.shape==y.shape==w.shape==(2,2,3)
    np.testing.assert_allclose(p,pool_blocks(parent,4))
    np.testing.assert_allclose((y-p)[w>0],.2,atol=1e-6)
    assert (w>=0).all() and (w<=1).all()
    up=upsample_correction(torch.ones(2,2,3),parent.shape,4)
    torch.testing.assert_close(up,torch.ones_like(torch.as_tensor(parent)))

def test_coarse_model_identity_variable_phases_and_gradient():
    torch.manual_seed(12)
    p=torch.rand(4,8,12,12);s=p+.1;st=p.mean(0);coord=torch.zeros(3,*p.shape[1:])
    m=CoarseObservedRefiner(width=8)
    pred=m(p,s,st,[0,2,3],coord)
    torch.testing.assert_close(pred,p[[0,2,3]],rtol=0,atol=0)
    (pred-p[[0,2,3]]-.1).square().mean().backward()
    assert m.common_net.head.weight.grad.abs().sum()>0
    assert m.phase_net.head.weight.grad.abs().sum()>0

def test_coarse_sample_matches_full_interpolation():
    from rstar_marvel.observed_coarse import sample_coarse_correction
    x=torch.rand(2,4,5,6);shape=(15,19,23);origin=(3,4,6);core=(6,7,8)
    full=torch.stack([upsample_correction(v,shape) for v in x])
    expected=full[:,3:9,4:11,6:14]
    torch.testing.assert_close(sample_coarse_correction(x,origin,core),expected,atol=1e-6,rtol=1e-5)

def test_full_coarse_inference_identity_and_no_label_contract():
    from rstar_marvel.observed_coarse import predict_coarse_volume
    import pytest
    rng=np.random.default_rng(2);p=rng.random((3,17,19,21),dtype=np.float32)
    v={'parent':p,'sparse':p+.1,'static':p.mean(0)}
    m=CoarseObservedRefiner(width=8)
    delta=predict_coarse_volume(m,v,device='cpu',amp=False)
    np.testing.assert_array_equal(delta,np.zeros_like(p))
    with pytest.raises(ValueError):predict_coarse_volume(m,{**v,'target':p},device='cpu',amp=False)

def test_dense_coarse_identity_extension_uses_complete_ordered_images():
    from rstar_marvel.observed_coarse import initialize_dense_coarse
    torch.manual_seed(13);p=torch.rand(4,8,12,12);s=p+.1;st=p.mean(0);coords=torch.zeros(3,*st.shape);ids=[0,2,3]
    a=CoarseObservedRefiner(width=8);b=CoarseObservedRefiner(width=8,architecture='dense_temporal')
    with torch.no_grad():a.phase_net.head.weight.normal_(0,.01);a.common_net.head.weight.normal_(0,.01)
    initialize_dense_coarse(b,a.state_dict());q0=a(p,s,st,ids,coords);q=b(p,s,st,ids,coords)
    torch.testing.assert_close(q,q0,atol=1e-6,rtol=1e-5);(q-p[ids]-.1).square().mean().backward();assert b.phase_net.stem.weight.grad[:,21:].abs().sum()>0

def test_coarse_residual_ensemble_is_weighted_and_identity_preserving():
    from rstar_marvel.observed_coarse import CoarseResidualEnsemble
    import pytest
    class Constant(torch.nn.Module):
        def __init__(self,d): super().__init__();self.d=d
        def forward(self,p,s,st,ids,coords): return p[ids]+self.d
    p=torch.ones(4,3,5,7);ids=[0,3];co=torch.zeros(3,*p.shape[1:])
    ens=CoarseResidualEnsemble([Constant(.1),Constant(.4)],[1,2])
    torch.testing.assert_close(ens(p,p,p[0],ids,co),p[ids]+.3)
    same=CoarseResidualEnsemble([Constant(0),Constant(0)],[1,1])
    torch.testing.assert_close(same(p,p,p[0],ids,co),p[ids],rtol=0,atol=0)
    for w in ([1,-1],[0,0],[1,float('nan')],[1]):
        with pytest.raises(ValueError):CoarseResidualEnsemble([Constant(0),Constant(0)],w)
