import torch
from torch import Tensor
from ..contracts import Batch


def _derivative(v, dim):
    if v.shape[dim] == 1: return torch.zeros_like(v)
    delta = v.diff(dim=dim)
    return torch.cat((delta, delta.narrow(dim, delta.shape[dim]-1, 1)), dim)


@torch.no_grad()
def motion_diagnostics(displacement: Tensor, *, stage: int) -> dict:
    count = int((~torch.isfinite(displacement)).sum())
    if count:
        return {"nonfinite_count": count, "mean_displacement_voxel": None,
                "max_displacement_voxel": None, "nonpositive_jacobian_fraction": None}
    dims = 2 if stage == 1 else 3
    v = displacement[:, :, :dims]
    rows = []
    for i in range(dims):
        rows.append(torch.stack([_derivative(v[:, :, i], -1-j) + (1 if i == j else 0)
                                 for j in range(dims)], -1))
    jac = torch.stack(rows, -2)
    det = torch.linalg.det(jac)
    norm = displacement.norm(dim=2)
    return {"nonfinite_count": count, "mean_displacement_voxel": norm.mean().item(),
            "max_displacement_voxel": norm.max().item(),
            "nonpositive_jacobian_fraction": (det <= 0).float().mean().item()}


@torch.no_grad()
def image_metrics(prediction: Tensor, batch: Batch) -> dict:
    if batch.target is None: return {}
    valid = batch.valid_mask if batch.valid_mask is not None else torch.ones_like(prediction)
    if valid.sum() <= 0: raise ValueError("empty valid mask")
    error = prediction-batch.target
    mae = ((error.abs()*valid).sum()/valid.sum()).item()
    rmse = ((error.square()*valid).sum()/valid.sum()).sqrt().item()
    roi = None if batch.coronary_mask is None else valid*batch.coronary_mask
    roi_mae = None if roi is None or roi.sum() == 0 else ((error.abs()*roi).sum()/roi.sum()).item()
    result = {"mae": mae, "rmse": rmse, "roi_mae": roi_mae}
    if batch.meta and all(m.intensity_unit == "HU" for m in batch.meta):
        result.update(mae_hu=mae, rmse_hu=rmse)
    return result
