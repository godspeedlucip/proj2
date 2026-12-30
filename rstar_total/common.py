from datetime import datetime

import torch

from rstar4d.training.losses import compute_loss

from .context import PATCHES
from .reader import sampling


def temporal_l1(pred, target, valid):
    mask = valid[:, 1:] & valid[:, :-1]
    diff = (pred - target).diff(dim=1).abs()
    return diff.masked_fill(~mask, 0.0).sum() / mask.sum().clamp_min(1)


def loss_fn(out, y, valid):
    # Physical SSIM over valid 11x11 XY windows, plus temporal fidelity.
    parts = compute_loss(
        out[:, None],
        y[:, None],
        valid[:, None],
        2,
        dict(
            kind="physical_ssim",
            ssim_weight=0.1,
            window=[0.0, 0.05],
            normalization=dict(scale=0.02, offset=0.0),
        ),
    )
    tmp = temporal_l1(out, y, valid)
    mse = ((out - y).square() * valid).sum() / valid.sum()
    loss = parts["total"] + 3 * mse + 0.05 * tmp
    return loss, dict(
        l1=float(parts["l1"]), mse=float(mse), ssim=float(parts["ssim"]), temporal=float(tmp)
    )


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def prepare(batch, lookup, epoch, draw, device):
    row = lookup[batch["case_id"][0]]
    shape = tuple(batch["arrays"][0].shape[-3:])
    assert row["split"] == "train" and batch["route"] == ["b2nd"] and shape in PATCHES
    assert draw - 1 == batch["draw"].item()
    x, y, mask = sampling.transfer(batch, device)
    assert x.shape == (1, 2, 10, *shape) and torch.isfinite(x).all() and torch.isfinite(y).all()
    assert mask.float().mean() >= 0.5 and mask.reshape(10, -1).any(1).all()
    y, valid = y[:, 0], mask[:, 0]
    rates = valid[0].float().mean((-2, -1)).amin(0)
    ok = rates.ge(0.50).nonzero().flatten().cpu()
    if len(ok) < 2:
        ok = rates.topk(2).indices.cpu()
    gen = torch.Generator().manual_seed(2026 + epoch * 256 + draw)
    pick = ok[torch.randperm(len(ok), generator=gen)[:2]].sort().values.tolist()
    meta = dict(
        series=row["series"], shape=list(shape), origin=batch["origin"][0].tolist(), train_z=pick
    )
    return x, y, valid, pick, meta


def update(m, opt, loss):
    assert torch.isfinite(loss)
    loss.backward()
    norms = {}
    for g in opt.param_groups:
        params = g["params"]
        assert all(p.grad is not None for p in params)
        norms[g["name"]] = float(torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True))
    opt.step()
    return norms
