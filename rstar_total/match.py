"""Use the reference path on CPU and the original Triton kernels for BF16 planes."""

import torch

from .attention import match_planes


def match(q, k, chunk=512):
    if (
        not q.is_cuda
        or q.dtype != torch.bfloat16
        or k.dtype != q.dtype
        or q.shape != k.shape
        or q.shape[1] not in (64, 128, 256)
        or q.shape[-2] * q.shape[-1] % 64
    ):
        return match_planes(q, k, chunk)
    from .triton_match import _Match

    rows = [x.flatten(2).transpose(1, 2).contiguous() for x in (q, k)]
    return _Match.apply(*rows)
