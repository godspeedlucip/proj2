import inspect
import torch
from rstar_marvel.observed_refiner import ObservedMotionRefiner,observed_loss

def inputs():
    torch.manual_seed(1)
    p=torch.randn(3,8,12,12)*.1+1
    return p,p+torch.randn_like(p)*.05,p.mean(0),torch.tensor([.4,.5,.5]),[0,2],torch.zeros(3,8,12,12)

def test_no_par_forward_identity_multiple_targets():
    m=ObservedMotionRefiner(width=8,motion_width=4)
    p,s,st,sp,ts,co=inputs()
    assert not {'raw','parts','fractions','coefficients'} & set(inspect.signature(m.forward).parameters)
    pred,aux=m(p,s,st,sp,ts,co)
    torch.testing.assert_close(pred,p[ts],atol=0,rtol=0)
    torch.testing.assert_close(aux['dynamic'],st.expand(2,*st.shape),atol=0,rtol=0)
    assert aux['fields_mm'].shape==(2,3,3,*st.shape)
    assert aux['fields_mm'][0,0].abs().max()==0
    assert aux['fields_mm'][1,2].abs().max()==0
    assert aux['support'].all()

def test_observed_fixed_roi_loss_gradient_and_shared_target():
    m=ObservedMotionRefiner(width=8,motion_width=4)
    p,s,st,sp,ts,co=inputs()
    pred,aux=m(p,s,st,sp,ts,co)
    roi=torch.ones_like(pred,dtype=torch.bool)
    goal=p[ts]+.05
    loss,report=observed_loss(pred,aux,goal,roi,spacing=sp,source_gt=p+.05,
                              shared_target=torch.ones_like(st)*.05)
    loss.backward()
    assert torch.isfinite(loss) and m.phase_net.head.weight.grad.abs().sum()>0
    assert m.common_net.head.weight.grad.abs().sum()>0
    assert report['coverage']==1.

def test_motion_selection_identity_is_neutral_on_fixed_roi():
    from rstar_marvel.observed_refiner import target_alignment_sse
    m=ObservedMotionRefiner(width=8,motion_width=4)
    p,s,st,sp,ts,co=inputs()
    _,aux=m(p,s,st,sp,ts,co,refine=False)
    roi=torch.ones_like(p[ts],dtype=torch.bool)
    before,after,n=target_alignment_sse(p,ts,aux['sampling_grid'],roi)
    assert n==roi.sum()*len(p)
    assert abs(float(before)-float(after))<1e-4

def test_ema_update_does_not_modify_online_model():
    from rstar_marvel.observed_refiner import update_ema
    e=torch.nn.Linear(2,1,bias=False);m=torch.nn.Linear(2,1,bias=False)
    with torch.no_grad():e.weight.fill_(2);m.weight.fill_(4)
    update_ema(e,m,.75)
    torch.testing.assert_close(e.weight,torch.full_like(e.weight,2.5))
    torch.testing.assert_close(m.weight,torch.full_like(m.weight,4.))

def test_sequence_context_preserves_frozen_base_at_initialization_and_learns():
    p,s,st,sp,ts,co=inputs()
    base=ObservedMotionRefiner(width=8,motion_width=4)
    m=ObservedMotionRefiner(width=8,motion_width=4,architecture='sequence')
    from rstar_marvel.observed_refiner import initialize_sequence_context
    initialize_sequence_context(m,base.state_dict())
    baseline,_=base(p,s,st,sp,ts,co)
    pred,aux=m(p,s,st,sp,ts,co)
    torch.testing.assert_close(pred,baseline,atol=0,rtol=0)
    assert aux['context_attention'].shape==(len(ts),len(p),*st.shape)
    torch.testing.assert_close(aux['context_attention'].sum(1),torch.ones_like(pred))
    pred.add(-p[ts]-.05).square().mean().backward()
    assert m.context_net.head.weight.grad.abs().sum()>0

def test_registration_architecture_identity_fields_and_label_gradient():
    p,s,st,sp,ts,co=inputs()
    m=ObservedMotionRefiner(width=8,motion_width=4,architecture='registration')
    pred,aux=m(p,s,st,sp,ts,co)
    assert pred.shape==p[ts].shape and torch.isfinite(pred).all()
    assert aux['fields_mm'].shape==(2,3,3,*st.shape)
    assert aux['fields_mm'].abs().max()==0 and aux['support'].all()
    roi=torch.ones_like(pred,dtype=torch.bool)
    loss,r=observed_loss(pred,aux,p[ts],roi,spacing=sp,source_gt=p,alignment_weight=1.)
    loss.backward()
    assert m.motion_encoder.refine_head.weight.grad is not None
    assert m.motion_encoder.refine_head.weight.grad.abs().sum()>0

def test_registration_reference_field_is_training_loss_only():
    p,s,st,sp,ts,co=inputs();m=ObservedMotionRefiner(width=8,motion_width=4,architecture='registration')
    pred,aux=m(p,s,st,sp,ts,co,motion=True,refine=False)
    roi=torch.ones_like(pred,dtype=torch.bool);ref=torch.ones_like(aux['fields_mm'])*.3
    ref[0,0]=0;ref[1,2]=0
    loss,report=observed_loss(pred,aux,p[ts],roi,spacing=sp,recon_weight=0,alignment_weight=0,prior_weight=0,shared_weight=0,temporal_weight=0,reference_fields=ref,field_weight=.1)
    assert report['reference_field_mse']>0
    loss.backward();assert m.motion_encoder.refine_head.weight.grad.abs().sum()>0

def test_dense_temporal_ordered_resample_and_mean_extension():
    from rstar_marvel.observed_refiner import ordered_phase_resample,initialize_dense_temporal
    x=torch.arange(10.).reshape(10,1,1,1)
    r=ordered_phase_resample(x,11,dim=0)
    torch.testing.assert_close(r[:,0,0,0],torch.linspace(0,9,11));assert r[0]==x[0] and r[-1]==x[-1]
    p,s,st,sp,ts,co=inputs();a=ObservedMotionRefiner(width=8,motion_width=4);b=ObservedMotionRefiner(width=8,motion_width=4,architecture='dense_temporal')
    with torch.no_grad():a.phase_net.head.weight.normal_(0,.01);a.common_net.head.weight.normal_(0,.01)
    initialize_dense_temporal(b,a.state_dict());q0,_=a(p,s,st,sp,ts,co);q,aux=b(p,s,st,sp,ts,co)
    torch.testing.assert_close(q,q0,atol=1e-6,rtol=1e-5)
    assert aux['support'].all()
    (q-p[ts]-.05).square().mean().backward();assert b.phase_net.stem.weight.grad[:,25:].abs().sum()>0


def test_phase_only_finetuning_preserves_motion_and_shared_parameters():
    from rstar_marvel.observed_refiner import ObservedMotionRefiner,freeze_except_phase_residual
    m=ObservedMotionRefiner(width=8,motion_width=4)
    freeze_except_phase_residual(m)
    names=[name for name,p in m.named_parameters() if p.requires_grad]
    assert names and all(name.startswith('phase_net.') for name in names)
    assert all(not p.requires_grad for name,p in m.named_parameters() if not name.startswith('phase_net.'))


def test_context_only_extension_freezes_original_mean_model():
    import pytest
    from rstar_marvel.observed_refiner import ObservedMotionRefiner,initialize_sequence_context,freeze_except_context_residual
    a=ObservedMotionRefiner(width=8,motion_width=4)
    b=ObservedMotionRefiner(width=8,motion_width=4,architecture='sequence')
    initialize_sequence_context(b,a.state_dict())
    freeze_except_context_residual(b)
    assert all(torch.equal(a.state_dict()[k],b.state_dict()[k]) for k in a.state_dict())
    assert all(name.startswith('context_')==p.requires_grad for name,p in b.named_parameters())
    with pytest.raises(ValueError):freeze_except_context_residual(a)
