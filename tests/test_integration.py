import pytest
import torch


def test_zero_constant_and_invalid_steps():
    from marvel.motion.integration import integrate_svf
    v = torch.full((2, 3, 3, 2, 3, 4), 0.25, dtype=torch.float64)
    assert torch.equal(integrate_svf(v*0), v*0)
    torch.testing.assert_close(integrate_svf(v), v)
    with pytest.raises(ValueError): integrate_svf(v, steps=-1)


@pytest.mark.parametrize("k", [1, 12])
def test_reconstruction_identity_and_chunk_gradients(k):
    from marvel.reconstruction.warp_sum import reconstruct
    p = torch.randn(1, k, 3, 4, 5, dtype=torch.float64)
    z = torch.zeros(1, k, 3, 3, 4, 5, dtype=p.dtype)
    torch.testing.assert_close(reconstruct(p, z), p.sum(1, keepdim=True))
    d = (z+0.17).requires_grad_()
    full = reconstruct(p, d)
    g = torch.autograd.grad(full.square().mean(), d)[0]
    chunk = reconstruct(p, d, chunk_size=1)
    gc = torch.autograd.grad(chunk.square().mean(), d)[0]
    torch.testing.assert_close(full, chunk)
    torch.testing.assert_close(g, gc)
    assert g.isfinite().all() and g.abs().sum() > 0


def test_end_to_end_motion_gradcheck():
    from marvel.motion.integration import integrate_svf
    from marvel.reconstruction.warp_sum import reconstruct
    p = torch.randn(1, 1, 2, 3, 3, dtype=torch.float64)
    v = torch.full((1, 1, 3, 2, 3, 3), 0.19, dtype=p.dtype, requires_grad=True)
    assert torch.autograd.gradcheck(lambda t: reconstruct(p, integrate_svf(t, 2)), (v,), fast_mode=True)
