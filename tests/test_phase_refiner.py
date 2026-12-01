import pytest
import torch

from rstar_marvel.phase_refiner import PhaseRefiner, phase_refiner_loss

@pytest.mark.parametrize('t', [10,11])
def test_refiner_zero_initialization_and_same_phase_identity(t):
    torch.manual_seed(2)
    shape=(8,16,16)
    parent=torch.rand(t,*shape)
    sparse=torch.rand_like(parent)
    parts=torch.randn_like(parent)/t
    raw=parts.sum(0)
    static=raw*.9+.1
    model=PhaseRefiner(width=8,motion_width=4)
    pred,aux=model(parent,sparse,static,raw,parts,torch.ones(t)/t,
                   torch.tensor([.375,.48,.48]),(.9, .002),3)
    torch.testing.assert_close(pred,parent[3],atol=0,rtol=0)
    torch.testing.assert_close(aux['dynamic'],static,atol=1e-6,rtol=0)
    assert torch.count_nonzero(aux['fields_mm'][3])==0
    assert aux['support'].all()
    roi=torch.ones(shape,dtype=torch.bool)
    loss, report=phase_refiner_loss(pred,aux,parent[3]+.1,roi)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert report['voxel_count']==roi.sum().item()
    assert any(p.grad is not None and p.grad.abs().max()>0 for p in model.parameters())

def test_phase_refiner_loss_does_not_drop_unsupported_voxels():
    shape=(4,4,4)
    pred=torch.ones(shape,requires_grad=True)
    target=torch.zeros(shape)
    roi=torch.ones(shape,dtype=torch.bool)
    aux={'support':torch.zeros_like(roi),'dynamic':pred,'fields_mm':torch.zeros(2,3,*shape),
         'overflow_mm':torch.ones(2,3,*shape)}
    loss,report=phase_refiner_loss(pred,aux,target,roi)
    assert report['voxel_count']==roi.numel()
    assert report['coverage']==0.
    loss.backward()
    assert pred.grad.gt(0).all()

def test_pull_axis_direction_in_mm_and_static_fallback():
    shape=(6,8,8)
    parent=torch.zeros((2,*shape))
    parts=parent.clone()
    parts[1]=torch.arange(shape[0],dtype=torch.float32)[:,None,None]*.1
    raw=parts.sum(0)
    spacing=torch.tensor([.4,.6,.8])
    model=PhaseRefiner(width=8,motion_width=4,max_displacement_mm=4.)
    with torch.no_grad():
        model.motion_decoder[-1].bias[0]=torch.atanh(spacing[0]/4.)
        pred,aux=model(parent,parent,raw,raw,parts,torch.tensor([.5,.5]),
                       spacing,(1.,0.),0,refine=False)
    torch.testing.assert_close(aux['fields_mm'][1,0],torch.full(shape,.4))
    torch.testing.assert_close(pred[:-1],raw[:-1]+.1,rtol=1e-5,atol=1e-6)
    torch.testing.assert_close(pred[-1],raw[-1],rtol=0,atol=0)
    assert aux['support'][:-1].all() and not aux['support'][-1].any()

def test_residual_variant_learns_an_observed_correction():
    torch.manual_seed(17)
    shape=(6,12,12);t=2
    parent=torch.randn(t,*shape)*.1+1.
    sparse=parent+torch.randn_like(parent)*.15
    parts=parent/2.
    raw=parts.sum(0)
    model=PhaseRefiner(width=8,motion_width=4,architecture='resnet')
    args=(parent,sparse,raw,raw,parts,torch.tensor([.5,.5]),torch.ones(3),(1.,0.),0)
    target=parent[0]+.15*(sparse[0]-parent[0])
    opt=torch.optim.Adam(model.parameters(),lr=1e-3)
    initial=(parent[0]-target).square().mean().item()
    pred,_=model(*args,motion=False)
    torch.testing.assert_close(pred,parent[0],rtol=0,atol=0)
    for _ in range(35):
        opt.zero_grad()
        pred,_=model(*args,motion=False)
        loss=(pred-target).square().mean()
        loss.backward()
        opt.step()
    pred,_=model(*args,motion=False)
    assert (pred-target).square().mean().item()<initial*.45

def test_motion_warmup_can_exclude_final_reconstruction_gradient():
    shape=(4,4,4)
    pred=torch.ones(shape,requires_grad=True)
    dynamic=torch.ones(shape,requires_grad=True)
    roi=torch.ones(shape,dtype=torch.bool)
    aux={'support':roi,'dynamic':dynamic,'fields_mm':torch.zeros(2,3,*shape),
         'overflow_mm':torch.zeros(2,3,*shape)}
    loss,_=phase_refiner_loss(pred,aux,torch.zeros(shape),roi,recon_weight=0.,prior_weight=.05)
    loss.backward()
    assert torch.count_nonzero(pred.grad)==0
    assert dynamic.grad.gt(0).all()

def test_dual_resnet_has_shared_phase_correction_and_fixed_roi_loss():
    torch.manual_seed(10)
    shape=(6,12,12);t=3
    parent=torch.rand(t,*shape)
    sparse=parent+.1
    parts=parent/t
    raw=parts.sum(0)
    model=PhaseRefiner(width=8,motion_width=4,architecture='dual_resnet')
    args=(parent,sparse,raw,raw,parts,torch.ones(t)/t,torch.ones(3),(1.,0.))
    a,aux=model(*args,0,motion=False)
    b,aux_b=model(*args,2,motion=False)
    torch.testing.assert_close(a,parent[0],rtol=0,atol=0)
    torch.testing.assert_close(b,parent[2],rtol=0,atol=0)
    torch.testing.assert_close(aux['shared_residual'],aux_b['shared_residual'],rtol=0,atol=0)
    roi=torch.ones(shape,dtype=torch.bool)
    loss,_=phase_refiner_loss(a,aux,parent[0]+.05,roi,shared_target=torch.full(shape,.05),shared_weight=.3)
    loss.backward()
    assert model.shared_net.head.weight.grad.abs().sum()>0

def test_reference_field_loss_supervises_fixed_region_without_model_input():
    shape=(4,4,4); t=2
    pred=torch.zeros(shape,requires_grad=True)
    field=torch.zeros(t,3,*shape,requires_grad=True)
    roi=torch.ones(shape,dtype=torch.bool)
    aux={'support':roi,'dynamic':pred,'fields_mm':field,'overflow_mm':torch.zeros_like(field)}
    reference=torch.ones_like(field)*.4
    loss,report=phase_refiner_loss(pred,aux,torch.zeros(shape),roi,reference_fields=reference,field_weight=.1)
    loss.backward()
    assert field.grad.lt(0).all()
    assert report['reference_field_mse']>0.
