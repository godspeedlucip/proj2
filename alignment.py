"""Training-only WGAN-GP on a shared RSTAR Stage-II prior feature.
No replacement layers or critic state are needed at inference.
"""
from __future__ import annotations
import torch
from torch import nn
from rstar4d.models.model import forward_volume
from rstar4d.training.losses import compute_loss
from rstar4d.training.prior_supervision import has_prior_supervision, prior_supervision_loss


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
    return input_features(model, prior)


def input_features(model, inputs):
    """Normalized BZYX prior or B,2,Z,Y,X [FDK, prior]. conv1 does not mix phases."""
    if inputs.ndim == 4:
        inputs = torch.stack((torch.zeros_like(inputs), inputs), 1)
    if inputs.ndim != 5 or inputs.shape[1] != 2 or inputs.shape[2] % 2:
        raise ValueError("Expected [B,2,Z,Y,X] phase/Prior with even Z")
    x = inputs.unsqueeze(2)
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


class RSTARFDA(nn.Module):
    """One reconstruction network and a training-only WGAN-GP critic.

    The two domains share the Stage II stem. Its inputs can include the sparse
    phase paired with its own prior. No label or model output goes to the critic.
    """

    def __init__(self, rstar, side=64):
        super().__init__()
        if getattr(rstar, "stage", None) != 2:
            raise ValueError("RSTARFDA requires Stage II")
        self.rstar = rstar
        self.critic = Critic(channels=rstar.conv1.conv1.out_channels, size=side)

    def forward(self, x, return_aux=False):
        """Reconstruct all phases from [B,2,T,Z,Y,X]. No critic on this path."""
        return forward_volume(self.rstar, x, return_aux=return_aux)

    def features(self, source, real):
        if source.shape != real.shape:
            raise ValueError("FDA must use the same input layout and patch shape in both domains")
        return input_features(self.rstar, source), input_features(self.rstar, real)

    def objectives(self, batch, loss_config, priors=None, weight=0.):
        """Differentiable RSTAR objective, with the critic fixed during this step."""
        x, target, valid = batch
        if has_prior_supervision(loss_config):
            prediction, aux = self(x, return_aux=True)
            extra = prior_supervision_loss(aux, x[:, 1:2], target, valid, loss_config)["total"]
        else:
            prediction, extra = self(x), 0.
        recon = compute_loss(prediction, target, valid, 2, loss_config)["total"] + extra
        terms = {"recon": recon, "total": recon}
        if weight:
            if priors is None:
                raise ValueError("FDA requires both simulated and real priors")
            terms["align"] = alignment_loss(self.critic, *self.features(*priors))
            terms["total"] = recon + weight * terms["align"]
        return terms

    def optimizers(self, lr, critic_lr, scope="full"):
        """Call once per run after moving the complete module to its device."""
        self.train()
        if scope == "prior-only":
            optimizer, hook = prior_only_optimizer(self.rstar, lr)
        elif scope == "full":
            self.rstar.requires_grad_(True)
            # Preserve the frozen reference transformer in optional STAM checkpoints.
            if self.rstar.stam is not None:
                self.rstar.stam.sam.requires_grad_(False)
            optimizer = torch.optim.Adam((p for p in self.rstar.parameters() if p.requires_grad), lr=lr)
            hook = None
        else:
            raise ValueError(f"Unknown training scope: {scope}")
        critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=critic_lr, betas=(0., .9))
        return optimizer, critic_optimizer, hook
