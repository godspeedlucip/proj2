"""Memory-bounded full plane cosine match + probability of the selected raw logit.

Q and K are BF16 VGG outputs. Each tile accumulates the inner products in
FP32. For each query its norm is constant over keys and cancels in argmax.
The backward treats the hard index as constant, as in the reference.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _find(
    Q, K, INV, IDX, P, MAX, DEN, N: tl.constexpr, C: tl.constexpr, M: tl.constexpr, B: tl.constexpr
):
    plane = tl.program_id(1)
    i = tl.program_id(0) * M + tl.arange(0, M)
    c = tl.arange(0, C)
    j = tl.arange(0, B)
    q = tl.load(Q + (plane * N + i[:, None]) * C + c[None, :])
    best = tl.full((M,), -float("inf"), tl.float32)
    idx = tl.zeros((M,), tl.int32)
    win = tl.zeros((M,), tl.float32)
    peak = tl.full((M,), -float("inf"), tl.float32)
    den = tl.zeros((M,), tl.float32)
    for start in range(0, N, B):
        k = tl.load(K + (plane * N + start + j[None, :]) * C + c[:, None])
        inv = tl.load(INV + plane * N + start + j)
        score = tl.dot(q, k)
        r = score * inv[None, :]
        mx, ix = tl.max(r, 1, return_indices=True)
        sel = tl.sum(tl.where(j[None, :] == ix[:, None], score, 0.0), 1)
        win = tl.where(mx > best, sel, win)
        idx = tl.where(mx > best, ix + start, idx)
        best = tl.maximum(best, mx)
        new_peak = tl.maximum(peak, tl.max(score, 1))
        den = den * tl.exp(peak - new_peak) + tl.sum(tl.exp(score - new_peak[:, None]), 1)
        peak = new_peak
    off = plane * N + i
    tl.store(IDX + off, idx)
    tl.store(P + off, tl.exp(win - peak) / den)
    tl.store(MAX + off, peak)
    tl.store(DEN + off, den)


@triton.jit
def _back(
    Q,
    K,
    IDX,
    SCALE,
    MAX,
    DEN,
    OUT,
    N: tl.constexpr,
    C: tl.constexpr,
    M: tl.constexpr,
    B: tl.constexpr,
    FOR_Q: tl.constexpr,
):
    plane = tl.program_id(1)
    i = tl.program_id(0) * M + tl.arange(0, M)
    c = tl.arange(0, C)
    j = tl.arange(0, B)
    off = plane * N + i
    ptr = off[:, None] * C + c[None, :]
    if FOR_Q:
        a = tl.load(Q + ptr)
        idx = tl.load(IDX + off)
        peak = tl.load(MAX + off)
        scale = tl.load(SCALE + off)
        den = tl.load(DEN + off)
    else:
        a = tl.load(K + ptr)
    acc = tl.zeros((M, C), tl.float32)
    for start in range(0, N, B):
        col = plane * N + start + j
        wp = col[:, None] * C + c[None, :]
        if FOR_Q:
            b = tl.load(K + wp)
            logits = tl.dot(a, tl.trans(b))
            prob = tl.exp(logits - peak[:, None]) / den[:, None]
            ds = ((idx[:, None] == start + j[None, :]).to(tl.float32) - prob) * scale[:, None]
        else:
            b = tl.load(Q + wp)
            logits = tl.dot(a, tl.trans(b))
            jj = tl.load(IDX + col)
            top = tl.load(MAX + col)
            factor = tl.load(SCALE + col)
            denom = tl.load(DEN + col)
            prob = tl.exp(logits - top[None, :]) / denom[None, :]
            ds = ((jj[None, :] == i[:, None]).to(tl.float32) - prob) * factor[None, :]
        acc += tl.dot(ds.to(tl.bfloat16), b)
    tl.store(OUT + ptr, acc)


class _Match(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k):
        planes, n, d = q.shape
        inv = torch.linalg.vector_norm(k, dim=2, dtype=torch.float32).clamp_min_(1e-12).reciprocal_()
        ix = torch.empty((planes, n), dtype=torch.int32, device=q.device)
        p, top, den = [torch.empty_like(inv) for _ in range(3)]
        m = 64 if d < 256 else 32
        _find[(n // m, planes)](q, k, inv, ix, p, top, den, n, d, m, 64, num_warps=4, num_stages=2)
        ctx.save_for_backward(q, k, ix, p, top, den)
        return ix.long(), p

    @staticmethod
    def backward(ctx, _, grad):
        q, k, ix, p, top, den = ctx.saved_tensors
        scale = (grad * p).contiguous()
        planes, n, d = q.shape
        dq, dk = torch.empty_like(q), torch.empty_like(k)
        m = 64 if d < 256 else 32
        for dest, for_q in ((dq, True), (dk, False)):
            _back[(n // m, planes)](
                q, k, ix, scale, top, den, dest, n, d, m, 64, for_q, num_warps=4, num_stages=2
            )
        return dq, dk
