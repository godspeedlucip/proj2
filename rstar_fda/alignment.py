"""Training-only WGAN-GP on a shared RSTAR Stage-II prior feature.
No replacement layers or critic state are needed at inference.
"""
from __future__ import annotations
import torch
from torch import nn


class Critic(nn.Module):
    """One real score per axial feature patch. No batch coupling or sigmoid."""
    def __init__(self, channels=16, size=64):
        super().__init__()
        if size < 16 or size % 8:
            raise ValueError("Patch side must be a multiple of 8 and >= 16")
        blocks = []
        for width in (32, 64, 64):
            blocks += [nn.Conv2d(channels, width, 4, 2, 1), nn.LeakyReLU(0.2)]
            channels = width
        self.layers = nn.Sequential(*blocks, nn.Flatten(), nn.Linear(width*(size//8)**2, 1))

    def forward(self, x):
        return self.layers(x).flatten()


def prior_features(model, prior):
    """Normalized BZYX -> (B*Z/2,C,Y,X). The actual conv1 block has no T filter."""
    if prior.ndim != 4 or prior.shape[1] % 2:
        raise ValueError("Expected normalized [B,Z,Y,X], with Z even")
    x = torch.stack((torch.zeros_like(prior), prior), 1).unsqueeze(2)
    f = model.conv1(x).squeeze(2)
    return f.transpose(1, 2).flatten(0, 1).contiguous()


def gradient_penalty(critic, source, target):
    """Two-sided penalty on individual source/target interpolants, in float32."""
    if source.shape != target.shape:
        raise ValueError("Source and target feature batches must be the same size")
    with torch.autocast(device_type=source.device.type, enabled=False):
        a = torch.rand((len(source), 1, 1, 1), device=source.device)
        mix = (a*source.detach().float() + (1-a)*target.detach().float()).requires_grad_()
        g, = torch.autograd.grad(critic(mix).sum(), mix, create_graph=True)
        return (g.flatten(1).norm(2, dim=1)-1).square().mean()


def critic_step(critic, optimizer, source, target, gp_weight=10.):
    critic.requires_grad_(True)
    optimizer.zero_grad(set_to_none=True)
    source, target = source.detach().float(), target.detach().float()
    gap = critic(source).mean() - critic(target).mean()
    gp = gradient_penalty(critic, source, target)
    loss = gp_weight*gp - gap
    if not torch.isfinite(loss):
        raise FloatingPointError("Invalid critic loss")
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    critic.requires_grad_(False)
    return gap.detach(), gp.detach()


def alignment_loss(critic, source, target):
    """Both domains depend on the same trainable weights. Keep both gradients."""
    critic.requires_grad_(False)
    return critic(source).mean() - critic(target).mean()


def prior_only_optimizer(model, lr):
    """Restrict *both* losses to the original first XY convolution's prior slice.

    Use this new Adam without weight decay or old momentum. The hook applies to
    the complete backward pass. Other parameters stay frozen, including bias.
    """
    if getattr(model, "stage", None) != 2:
        raise ValueError("Expected a Stage II RSTAR module")
    kernel = model.conv1.conv1.weight
    if tuple(kernel.shape) != (16, 2, 1, 3, 3):
        raise ValueError("Unexpected input stem. Check [phase, prior] ordering")
    model.eval().requires_grad_(False)
    kernel.requires_grad_(True)
    mask = torch.zeros_like(kernel)
    mask[:, 1] = 1
    hook = kernel.register_hook(lambda g: g * mask)
    return torch.optim.Adam([kernel], lr=lr, weight_decay=0.), hook
