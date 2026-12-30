"""Whole-scan physical-domain metrics. All accumulators use float64."""

import math

import numpy as np
import torch
from torch.nn import functional as F

W = 0.05
g = np.exp(-0.5 * (np.arange(-5, 6) / 1.5) ** 2)
g = (g / g.sum()).tolist()


def blur(a, dim):
    n = a.size(dim) - 10
    b = a.narrow(dim, 0, n) * g[0]
    for offset, weight in enumerate(g[1:], 1):
        b.add_(a.narrow(dim, offset, n), alpha=weight)
    return b


def ssim_valid(x, y, m):
    x = x.clamp(0, W)
    y = y.clamp(0, W)
    ux, uy, xx, yy, xy = blur(blur(torch.stack([x, y, x.square(), y.square(), x * y]), -2), -1)
    c1 = (0.01 * W) ** 2
    c2 = (0.03 * W) ** 2
    vx = xx - ux * ux
    vy = yy - uy * uy
    cov = xy - ux * uy
    a = ((2 * ux * uy + c1) * (2 * cov + c2)) / ((ux * ux + uy * uy + c1) * (vx + vy + c2))
    # A center is valid only if all 121 entries are valid. No reflected edge cells.
    mask = F.max_pool2d(F.max_pool2d((~m).float(), (1, 11), stride=1), (11, 1), stride=1) == 0
    return a.masked_fill_(~mask, 0).sum((1, 2, 3)), mask.sum((1, 2, 3))


def stats(values):
    n, sse, ae, ns, ss = values
    assert n > 0 and ns > 0
    mse = sse / n
    return dict(
        valid_voxels=int(n),
        ssim_centers=int(ns),
        mse=mse,
        mae=ae / n,
        rmse=math.sqrt(mse),
        psnr=10 * math.log10(W * W / mse),
        ssim=ss / ns,
    )


@torch.no_grad()
def score(pred, gt, valid, chunk=5):
    assert pred.ndim == 4 and pred.shape == gt.shape == valid.shape and valid.dtype == torch.bool
    nt, nz = pred.shape[:2]
    dev = pred.device

    def zeros(*s):
        return torch.zeros(s, dtype=torch.float64, device=dev)

    phase = zeros(nt, 5)
    pair = zeros(nt - 1, 4)
    amp = zeros(3)
    for i in range(0, nz, chunk):
        part = (slice(None), slice(i, i + chunk))
        x, y, m = pred[part].double(), gt[part].double(), valid[part]
        x = x.masked_fill(~m, 0)
        y = y.masked_fill(~m, 0)
        d = x - y
        sm, n = ssim_valid(x, y, m)
        dims = (1, 2, 3)
        phase += torch.stack([m.sum(dims), d.square().sum(dims), d.abs().sum(dims), n, sm], dim=-1)
        ok = m[1:] & m[:-1]
        dp = x.diff(dim=0).masked_fill_(~ok, 0)
        dg = y.diff(dim=0).masked_fill_(~ok, 0)
        pair += torch.stack(
            [ok.sum(dims), (dp - dg).abs().sum(dims), dp.abs().sum(dims), dg.abs().sum(dims)], dim=-1
        )
        common = m.all(0)

        def amplitude(z):
            return (z.amax(0) - z.amin(0)).masked_fill_(~common, 0).sum()

        amp += torch.stack([common.sum(), amplitude(x), amplitude(y)])
    phase, pair, amp = [z.cpu().numpy() for z in (phase, pair, amp)]
    assert all(np.isfinite(z).all() for z in (phase, pair, amp))
    a, b, c = amp.tolist()
    assert a > 0 and c > 0

    def temporal(values):
        n, s, p, q = values
        assert n > 0
        return dict(valid_pairs=int(n), diff_mae=s / n, mean_abs_change=p / n, gt_mean_abs_change=q / n)

    return dict(
        metrics=dict(
            **stats(phase.sum(0).tolist()),
            **temporal(pair.sum(0).tolist()),
            common_voxels=int(a),
            amplitude=b / a,
            gt_amplitude=c / a,
            amplitude_ratio=b / c,
        ),
        phases=[dict(phase=i + 1, **stats(it.tolist())) for i, it in enumerate(phase)],
        pairs=[dict(start=i + 1, end=i + 2, **temporal(it.tolist())) for i, it in enumerate(pair)],
    )


def verify(device):
    from rstar4d.evaluation.image_metrics import image_metrics

    rng = np.random.default_rng(2026)
    y = rng.uniform(-0.03, 0.09, (10, 4, 34, 37)).astype("f")
    x = y + rng.normal(0, 0.004, y.shape).astype("f")
    m = np.ones(x.shape, bool)
    m[:, :, 0:2] = False
    m[1, 0, 3:7, 11:16] = False
    m[6, 2, 13:16, 24:29] = False
    m[2, :, 10:12, 5:11] = False
    m[:, 3] = False

    def score_np():
        return score(*(torch.tensor(a, device=device) for a in (x, y, m)), chunk=2)

    r = score_np()
    s = r["metrics"]
    for j, w in enumerate([s, *r["phases"]]):
        k = slice(None) if j == 0 else slice(j - 1, j)
        ref = image_metrics(x[k], y[k], m[k])
        for name in ("valid_voxels", "ssim_centers", "ssim", "rmse", "mae"):
            assert math.isclose(w[name], ref[name], rel_tol=0, abs_tol=2e-11), (name, w[name], ref[name])
        assert math.isclose(w["mse"], ref["rmse"] ** 2, rel_tol=1e-11)
        assert math.isclose(w["psnr"], 20 * math.log10(0.05 / ref["rmse"]), abs_tol=1e-11)
    both = m[1:] & m[:-1]
    common = m.all(0)
    d = np.diff(x.astype("d") - y, axis=0)
    assert s["valid_pairs"] == int(both.sum()) and s["common_voxels"] == int(common.sum())
    assert abs(s["diff_mae"] - np.abs(d[both]).mean()) < 1e-13
    assert (
        abs(
            s["amplitude_ratio"]
            - np.ptp(x.astype("d"), 0)[common].mean() / np.ptp(y.astype("d"), 0)[common].mean()
        )
        < 1e-11
    )
    x[~m] = np.inf
    y[~m] = np.nan
    assert r == score_np()
    return dict(
        device=str(device),
        reference="rstar4d.evaluation.image_metrics",
        invalid_invariant=True,
        metrics=s,
    )
