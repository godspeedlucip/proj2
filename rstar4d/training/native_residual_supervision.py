"""Training-only decomposition of reconstruction residual into common/phase terms."""
import torch


def residual_supervision(aux,target,valid):
    if any(aux[name].shape!=target.shape for name in ('pre_residual','common_residual','phase_residual')) or valid.shape!=target.shape:
        raise ValueError('Native residual supervision shape mismatch')
    with torch.autocast(device_type=target.device.type,enabled=False):
        mask=valid.float();error=(target.float()-aux['pre_residual'].detach().float())
        common=(error*mask).sum(2,keepdim=True)/mask.sum(2,keepdim=True).clamp_min(1.)
        phase=error-common
        def mse(v):return (v.square()*mask).sum()/mask.sum().clamp_min(1.)
        common_loss=mse(aux['common_residual'].float()-common)
        phase_loss=mse(aux['phase_residual'].float()-phase)
        return {'common_loss':common_loss,'phase_loss':phase_loss,'common_target_mse':mse(common),
                'phase_target_mse':mse(phase),'common_pred_mse':mse(aux['common_residual'].detach().float()),
                'phase_pred_mse':mse(aux['phase_residual'].detach().float())}
