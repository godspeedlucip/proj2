from __future__ import annotations

import math
from time import perf_counter

import torch

from rstar4d.training.losses import compute_loss

from .infer import compose_case


def _optimized(adapter, parent, optimizer):
    parameters = [p for p in adapter.parameters() if p.requires_grad]
    actual = [p for group in optimizer.param_groups for p in group["params"]]
    if not parameters or {id(p) for p in parameters} != {id(p) for p in actual} or len(actual) != len(parameters):
        raise ValueError("Optimizer must contain exactly the trainable MP-Net parameters")
    if any(p.requires_grad for p in parent.parameters()):
        raise ValueError("All parent parameters must be frozen")
    return parameters


def _smoothness(velocities, grid):
    matrix = velocities[0].new_tensor(grid.affine)[:3, :3]
    spacing = torch.linalg.vector_norm(matrix, dim=0)
    values = []
    for field in velocities:
        mm = torch.einsum("ij,kjzyx->kizyx", matrix, field.flip(1))
        for axis, dim in enumerate(mm.shape[-3:]):
            if dim > 1:
                values.append((torch.diff(mm, dim=axis + 2) / spacing[axis]).square().mean())
    return torch.stack(values).mean() if values else velocities[0].sum() * 0


def losses(adapter, parent, case, target, roi, *, prior_weight, final_weight, smooth_weight, final_loss):
    if any(not math.isfinite(w) or w < 0 for w in (prior_weight, final_weight, smooth_weight)) or (
        prior_weight == 0 and final_weight == 0
    ):
        raise ValueError("Choose finite nonnegative weights with a nonzero supervised loss")
    prior, support, velocities = compose_case(adapter, case, training=True)
    target = torch.as_tensor(target, dtype=prior.dtype, device=prior.device)
    roi = torch.as_tensor(roi, dtype=torch.bool, device=prior.device)
    if target.shape != prior.shape or roi.shape != target.shape or not bool(torch.isfinite(target).all()):
        raise ValueError("Target and ROI must match ten finite target phases")
    valid = roi & support
    if not bool(valid.any()):
        raise ValueError("No valid supervised ROI voxels remain")
    total = prior.sum() * 0
    metrics = {"valid_voxels": int(valid.sum()), "prior_mae_per_mm": None,
               "normalized_final_loss": None, "svf_smoothness_mm_per_mm_squared": None}
    if prior_weight:
        mae = (prior - target).abs()[valid].mean()
        total = total + prior_weight * mae
        metrics["prior_mae_per_mm"] = float(mae.detach())
    if smooth_weight:
        if not velocities:
            raise ValueError("SVF smoothness needs a network that exposes velocity")
        smoothness = _smoothness(velocities, adapter.protocol.model_grid or case.grid)
        total = total + smooth_weight * smoothness
        metrics["svf_smoothness_mm_per_mm_squared"] = float(smoothness.detach())
    if final_weight:
        cbct = torch.as_tensor(case.sparse_fdk, dtype=prior.dtype, device=prior.device)
        prediction = parent(cbct[None], prior[None])
        result = compute_loss(prediction, parent.normalize(target)[None, None], valid[None, None], 2,
                              final_loss)["total"]
        total = total + final_weight * result
        metrics["normalized_final_loss"] = float(result.detach())
    return total, metrics


def train_step(adapter, parent, case, target, roi, optimizer, *, audit=False, **weights):
    parameters = _optimized(adapter, parent, optimizer)
    adapter.train()
    parent.eval()
    device = parameters[0].device
    if audit and device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    initial = [p.detach().clone() for p in parameters] if audit else None
    frozen = {k: v.detach().cpu().clone() for k, v in parent.state_dict().items()} if audit else None
    start = perf_counter()
    optimizer.zero_grad(set_to_none=True)
    total, metrics = losses(adapter, parent, case, target, roi, **weights)
    total.backward()
    gradients = [p.grad for p in parameters if p.grad is not None]
    if not bool(torch.isfinite(total)) or not gradients or any(not bool(torch.isfinite(g).all()) for g in gradients):
        raise FloatingPointError("Motion loss has missing or nonfinite gradients")
    optimizer.step()
    metrics.update(loss=float(total.detach()), parameters_with_gradients=len(gradients),
                   seconds=perf_counter() - start, device=str(device))
    if audit:
        current = parent.state_dict()
        if any(not torch.equal(v, current[k].detach().cpu()) for k, v in frozen.items()) or parent.training:
            raise RuntimeError("A frozen parent parameter or persistent buffer changed")
        changed = sum(not torch.equal(new, old) for new, old in zip(parameters, initial))
        if not changed:
            raise RuntimeError("The optimizer did not update any motion parameters")
        metrics.update(parent_state_unchanged=True, updated_parameter_tensors=changed,
                       peak_torch_cuda_bytes=(torch.cuda.max_memory_allocated(device) if device.type == "cuda"
                                              else None))
    return metrics
