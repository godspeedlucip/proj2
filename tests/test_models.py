import pytest
import torch


def tiny_model(k=12):
    from marvel.config import ModelConfig
    from marvel.models.mpnet import MPNet
    return MPNet(ModelConfig(k=k, channels=(2, 4, 4, 8, 8, 8), profile="debug"))


@pytest.mark.parametrize("k", [1, 4, 12])
def test_shapes_and_stage1_zero_z(k):
    m = tiny_model(k)
    m.configure_stage(1)
    x = torch.randn(2, 2, k, 1, 35, 37)
    out = m(x.transpose(-1, -2))
    assert out.shape == (2, k, 3, 1, 37, 35)
    assert torch.count_nonzero(out[:, :, 2]) == 0
    m.configure_stage(2)
    assert m(torch.randn(2, 2, k, 5, 35, 37)).shape == (2, k, 3, 5, 35, 37)
    with pytest.raises(ValueError): m(torch.randn(1, 2, k+1, 1, 32, 32))


def test_input_replication_and_scale():
    from marvel.models.mpnet import build_network_input
    p = torch.randn(2, 4, 3, 5, 7); f = p.sum(1, keepdim=True)
    x = build_network_input(p, f, 2)
    assert x.shape == (2, 2, 4, 3, 5, 7)
    torch.testing.assert_close(x[:, 0], f.expand(-1, 4, -1, -1, -1)/2)
    torch.testing.assert_close(x[:, 1], p*2)


def test_cross_dimension_order():
    from marvel.models.blocks import CrossDimensionSkip
    block = CrossDimensionSkip(2, 3, 6)
    with torch.no_grad():
        block.projection.weight.copy_(torch.eye(6).view(6, 6, 1, 1, 1))
        block.projection.bias.zero_()
    x = torch.arange(2*2*3*2*3*4).reshape(2, 2, 3, 2, 3, 4).float()
    torch.testing.assert_close(block(x), x.reshape(2, 6, 2, 3, 4))


def test_temporal_branch_respects_samples_and_neighbors():
    from marvel.models.blocks import MSTCBlock
    block = MSTCBlock(1, 1)
    with torch.no_grad():
        for p in block.parameters(): p.zero_()
        block.layers[0].temporal.weight[0, 0, 2, 0, 0] = 1
        block.layers[1].temporal.weight[0, 0, 1, 0, 0] = 1
    x = torch.arange(1, 1+2*4*2*3*5).view(2, 1, 4, 2, 3, 5).float()
    out = block(x)
    torch.testing.assert_close(out[:, :, :-1], x[:, :, 1:])
    assert torch.count_nonzero(out[:, :, -1]) == 0


def test_active_network_gradients():
    m = tiny_model(4); m.configure_stage(2)
    out = m(torch.randn(1, 2, 4, 3, 32, 32))
    out.square().mean().backward()
    assert m.head.weight.grad.isfinite().all()
    assert m.head.weight.grad.abs().sum() > 0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for n, p in m.named_parameters() if '.z.' in n)
