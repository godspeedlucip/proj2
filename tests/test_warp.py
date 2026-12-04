import pytest
import torch


def ramp(shape=(3, 5, 7), dtype=torch.float64):
    z, y, x = torch.meshgrid(*(torch.arange(n, dtype=dtype) for n in shape), indexing="ij")
    return (x + 10*y + 100*z)[None, None]


def test_identity_and_positive_axis_pull():
    from marvel.motion.warp import pull_warp
    im = ramp()
    u = torch.zeros(1, 3, *im.shape[2:], dtype=im.dtype)
    torch.testing.assert_close(pull_warp(im, u), im, atol=1e-10, rtol=1e-10)
    for axis, delta in enumerate((1, 10, 100)):
        v = u.clone(); v[:, axis] = 1
        torch.testing.assert_close(pull_warp(im, v)[..., :-1, :-1, :-1],
                                   (im + delta)[..., :-1, :-1, :-1])


def test_singleton_and_noncontiguous():
    from marvel.motion.warp import pull_warp
    im = ramp((1, 5, 7)).transpose(-1, -2)
    u = torch.zeros(1, 3, *im.shape[2:], dtype=im.dtype); u[:, 2] = 100
    torch.testing.assert_close(pull_warp(im, u), im)


def test_warp_gradcheck():
    from marvel.motion.warp import pull_warp
    im = ramp((2, 3, 4)).requires_grad_()
    u = torch.full((1, 3, 2, 3, 4), 0.23, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(pull_warp, (im, u), fast_mode=True)


def test_affine_resampling_preserves_world_vector():
    from marvel.motion.geometry import resample_displacement, voxel_to_world_vectors
    u = torch.zeros(1, 3, 3, 5, 7, dtype=torch.float64); u[:, 0] = 1
    src = torch.diag(torch.tensor([2., 1., 1., 1.], dtype=u.dtype))
    dst = torch.eye(4, dtype=u.dtype)
    out = resample_displacement(u, src, dst, (3, 5, 7))
    torch.testing.assert_close(out[:, 0], torch.full_like(out[:, 0], 2))
    swapped = dst.clone(); swapped[:3, :3] = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    turned = resample_displacement(u, src, swapped, (3, 5, 7))
    torch.testing.assert_close(voxel_to_world_vectors(turned, swapped), voxel_to_world_vectors(u, src))
    with pytest.raises(ValueError, match="affine"):
        resample_displacement(u, src*0, dst, (3, 5, 7))
