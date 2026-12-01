import numpy as np
import pytest
import torch
from rstar_marvel.observed_time_windows import window_metadata,TimeWindowPARRefiner

def test_window_metadata_identifies_mixed_observed_gates_not_true_phase_groups():
    groups=[tuple(range(3*j,3*j+3)) for j in range(12)];idx=list(range(36));gates=np.tile([1,2,3],12)
    hist,count=window_metadata(groups,idx,gates,[1,2,3]);np.testing.assert_allclose(hist,np.ones((12,3))/3);np.testing.assert_array_equal(count,np.ones(12)*3)
    bad=list(groups);bad[0]=(0,1,3);bad[1]=(2,4,5)
    with pytest.raises(ValueError):window_metadata(bad,idx,gates,[1,2,3])

@pytest.mark.parametrize('architecture',['mixed','highres'])
def test_time_window_adapter_identity_and_gradients(architecture):
    torch.manual_seed(11);p=torch.rand(3,8,12,12);s=p+.1;st=p.mean(0);ids=[0,2];base=p[ids]+.02
    shape=st.shape;raw=st;short=torch.randn(2,12,*shape)*.02;full=short*.7;hist=torch.full((2,12,3),1/3);counts=torch.ones(2,12)*5;coords=torch.zeros(3,*shape)
    m=TimeWindowPARRefiner(width=8,window_width=4,architecture=architecture);pred=m(p,s,st,base,raw,short,full,hist,counts,100,ids,coords)
    torch.testing.assert_close(pred,base,rtol=0,atol=0)
    (pred-base-.1).square().mean().backward();assert m.residual_net.head.weight.grad.abs().sum()>0

def test_time_window_volume_identity_requires_observations_only():
    from rstar_marvel.observed_time_windows import predict_time_window_volume
    from rstar_marvel.phase_data_v2 import CORE
    p=np.ones((2,*CORE),np.float32);arrays={'parent':p,'sparse':p.copy(),'static':p[0]}
    class Source:
        shape=CORE;phases=(1,2);views=120;raw_full=p[0];histograms=np.full((2,12,2),.5,np.float32);counts=np.ones((2,12),np.float32)*5
        def phase(self,i,progress=None):
            x=np.zeros((12,*CORE),np.float16);return x,x
    model=TimeWindowPARRefiner(width=4,window_width=4);result=predict_time_window_volume(model,Source(),arrays,p,device='cpu',amp=False)
    np.testing.assert_array_equal(result,np.zeros_like(p))
    with pytest.raises(ValueError):predict_time_window_volume(model,Source(),{**arrays,'target':p},p,device='cpu',amp=False)

def test_extra_window_batch_maps_selected_gate_indices_not_positions():
    from scripts.train_observed_time_windows import batch
    p=np.zeros((5,2,3,4),np.float32);s=p.copy();st=p[0];raw=st.copy();coords=np.zeros((3,*st.shape),np.float32)
    short=np.stack([np.ones((12,*st.shape),np.float32)*v for v in (1,4)])
    row=dict(parent=p,sparse=s,static=st,raw_full=raw,coords=coords,base=p.copy(),target=p.copy(),valid=np.ones_like(p,dtype=bool),short=short,full=short,histograms=np.full((2,12,5),.2,np.float32),counts=np.ones((2,12),np.float32),views=60,window_targets=(1,4))
    b=batch(row,[4],device='cpu');assert b['short'].shape[0]==1 and float(b['short'].mean())==4
    with pytest.raises(ValueError):batch(row,[0],device='cpu')

def test_gate_mixture_contrast_is_bounded_and_zero_for_identical_mixtures():
    from rstar_marvel.observed_time_windows import gate_mixture_contrast_weights
    h=torch.rand(2,12,5);h=h/h.sum(2,keepdim=True);w=gate_mixture_contrast_weights(h,[0,4],.05)
    torch.testing.assert_close(w.sum(1),torch.zeros(2),atol=1e-6,rtol=0)
    assert (w.abs().sum(1)<=2.00001).all()
    same=torch.full((2,12,5),.2);torch.testing.assert_close(gate_mixture_contrast_weights(same,[0,4]),torch.zeros(2,12),atol=1e-6,rtol=0)

def test_gate_contrast_extension_preserves_highres_prediction():
    from rstar_marvel.observed_time_windows import initialize_gate_contrast_extension
    torch.manual_seed(8);p=torch.rand(3,8,12,12);s=p+.1;st=p.mean(0);ids=[0,2];base=p[ids]+.02;shape=st.shape
    short=torch.randn(2,12,*shape)*.02;full=short*.7;hist=torch.rand(2,12,3);hist=hist/hist.sum(2,keepdim=True);counts=torch.ones(2,12)*5;coords=torch.zeros(3,*shape)
    a=TimeWindowPARRefiner(width=8,window_width=4,architecture='highres');b=TimeWindowPARRefiner(width=8,window_width=4,architecture='highres_mix')
    with torch.no_grad():a.residual_net.head.weight.normal_(0,.01);a.residual_net.direct.weight.normal_(0,.001)
    initialize_gate_contrast_extension(b,a.state_dict());x=(p,s,st,base,st,short,full,hist,counts,100,ids,coords)
    torch.testing.assert_close(a(*x),b(*x),atol=1e-6,rtol=1e-5)

def test_frozen_base_cache_key_binds_checkpoint_weights_and_context():
    from scripts.train_observed_time_windows import base_cache_key
    records=[{'sha256':'a','epoch':1,'motion':True},{'sha256':'b','epoch':2,'motion':True}]
    want=base_cache_key(records,[.25,.75],4,1.,'parent')
    assert want==base_cache_key(records,[.25,.75],4,1.,'parent')
    assert want!=base_cache_key(records,[.5,.5],4,1.,'parent')
    assert want!=base_cache_key(records,[.25,.75],2,1.,'parent')
    assert want!=base_cache_key(records,[.25,.75],4,.75,'parent')
