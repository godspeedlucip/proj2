import torch
from torch import Tensor
from torch.nn import functional as F
from ..config import LossConfig
from ..contracts import Batch


def compute_loss(prediction: Tensor, velocity: Tensor, batch: Batch, config: LossConfig, *, stage: int) -> dict[str, Tensor]:
    if batch.target is None: raise ValueError("loss requires target")
    if prediction.shape != batch.target.shape: raise ValueError("prediction/target shape mismatch")
    valid = batch.valid_mask if batch.valid_mask is not None else torch.ones_like(prediction)
    if (valid.flatten(1).sum(1) == 0).any(): raise ValueError("empty valid mask")
    error = (prediction - batch.target).abs() / config.intensity_scale
    image = (error*valid).sum()/valid.sum()
    if batch.coronary_mask is None:
        if config.require_roi or config.roi_weight: raise ValueError("coronary ROI required")
        roi = image*0
    else:
        roi = (error*valid*batch.coronary_mask).sum()/valid.sum()
    smooth = velocity.sum()*0
    for axis in ((-1, -2) if stage == 1 else (-1, -2, -3)):
        if velocity.shape[axis] > 1:
            smooth = smooth + velocity.diff(dim=axis).square().mean()
    total = image + config.roi_weight*roi + config.smoothness_weight*smooth
    return {"total": total, "image_l1": image, "roi_l1": roi, "smoothness": smooth}


def dilate_coronary_mask(mask: Tensor, radius: int = 4) -> Tensor:
    if radius < 0 or not isinstance(radius, int): raise ValueError("radius must be a nonnegative integer")
    if mask.ndim != 5 or mask.shape[1] != 1 or not ((mask == 0) | (mask == 1)).all():
        raise ValueError("mask must be binary [B,1,Z,Y,X]")
    q = torch.arange(-radius, radius+1, device=mask.device)
    z, y, x = torch.meshgrid(q, q, q, indexing="ij")
    kernel = ((x*x+y*y+z*z) <= radius*radius).to(dtype=torch.float32)[None, None]
    return (F.conv3d(mask.float(), kernel, padding=radius) > 0).to(mask.dtype)
