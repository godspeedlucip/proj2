import torch
from rstar_marvel.observed_motion_labels import expand_motion_labels

def test_label_expansion_preserves_components_and_reflection():
    raw=torch.zeros(2,3,3,2,3,4);raw[:,:,1]=.2;raw[:,:,2]=-.3
    a=expand_motion_labels(raw,(5,7,9),4.)
    b=expand_motion_labels(raw,(5,7,9),4.,(True,False))
    assert a.shape==(2,3,3,5,7,9)
    torch.testing.assert_close(a[:,:,0],b[:,:,0]);torch.testing.assert_close(a[:,:,1],-b[:,:,1]);torch.testing.assert_close(a[:,:,2],b[:,:,2])
