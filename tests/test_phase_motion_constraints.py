import torch
from rstar_marvel.phase_refiner import jacobian_determinant,phase_bending

def test_jacobian_of_identity_translation_and_fold():
    spacing=torch.tensor([.375,.5,.5])
    field=torch.zeros(2,3,5,6,7)
    assert torch.equal(jacobian_determinant(field,spacing),torch.ones(2,4,5,6))
    field[:,1]=2.
    assert torch.equal(jacobian_determinant(field,spacing),torch.ones(2,4,5,6))
    field[:,0]=-2.*spacing[0]*torch.arange(5)[None,:,None,None]
    torch.testing.assert_close(jacobian_determinant(field,spacing),-torch.ones(2,4,5,6))

def test_phase_bending_uses_ordered_states_not_cyclic_endpoint():
    # Synthetic acquisition moves min -> max -> min through the same ordered labels.
    # A linear state trajectory must not be penalized for its distinct endpoints.
    field=torch.arange(10,dtype=torch.float32)[:,None,None,None,None].expand(10,3,2,2,2).clone()
    assert phase_bending(field).item()==0.
    field[5]+=2.
    assert phase_bending(field).item()>0.

def test_restore_prior_warmup_changes_only_motion_parameters():
    from rstar_marvel.phase_refiner import PhaseRefiner,restore_motion_state
    model=PhaseRefiner(width=8,motion_width=4,architecture='resnet')
    before={k:v.clone() for k,v in model.state_dict().items()}
    replacement={k:v+1 for k,v in before.items()}
    restore_motion_state(model,replacement)
    after=model.state_dict()
    for k,v in before.items():
        expected=replacement[k] if k.startswith(('motion_encoder.','motion_decoder.')) else v
        torch.testing.assert_close(after[k],expected,atol=0,rtol=0)
