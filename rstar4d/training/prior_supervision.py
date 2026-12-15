"""Training-only local oracle labels for PIDA v4 alignment and blending.

Ground truth is only used in the optimizer objective. The inference graph
requires exactly the same two-channel paired input as unsupervised v4.
"""
import torch
from torch.nn import functional as F

WEIGHTS=('prior_gate_weight','prior_flow_weight','prior_warp_weight','prior_common_weight','prior_phase_weight')


def has_prior_supervision(config):
    return any(config.get(name,0)>0 for name in WEIGHTS)


@torch.no_grad()
def oracle_targets(base,prior,target,valid,block=(4,16,16),shift=4):
    """Choose the best convex blend and XY displacement per local phase block."""
    if base.ndim!=6 or base.shape[1]!=1 or any(x.shape!=base.shape for x in (prior,target,valid)):
        raise ValueError('Prior supervision requires matching B,1,T,Z,Y,X')
    if len(block)!=3 or any(v<1 for v in block) or shift<0:raise ValueError('Invalid local target geometry')
    b,_,t,z,h,w=base.shape;dims=(z,h,w);kernel=tuple(min(k,n) for k,n in zip(block,dims))
    with torch.autocast(device_type=base.device.type,enabled=False):
        def flat(x):return x.detach().float().reshape(b*t,1,z,h,w)
        base,prior,target,mask=[flat(x) for x in (base,prior,target,valid)]
        def pool(x):return F.avg_pool3d(x,kernel_size=kernel,stride=kernel,ceil_mode=True,count_include_pad=False)
        err=base-target;error0=pool(err.square()*mask)
        best=torch.zeros_like(error0);alpha_best=torch.zeros_like(best);dy_best=torch.zeros_like(best);dx_best=torch.zeros_like(best)
        # Identity first; strict comparison resolves exact ties toward unwarped prior.
        shifts=[(0,0)]+([(dy,dx) for dy in (-shift,0,shift) for dx in (-shift,0,shift) if (dy,dx)!=(0,0)] if shift else [])
        padded=F.pad(prior,(shift,shift,shift,shift,0,0),mode='replicate') if shift else prior
        for dy,dx in shifts:
            reference=padded[...,shift+dy:shift+dy+h,shift+dx:shift+dx+w] if shift else prior
            d=reference-base;dot=pool(err*d*mask);norm=pool(d.square()*mask)
            alpha=(-dot/norm.clamp_min(1e-12)).clamp(0,1)
            gain=(-2*alpha*dot-alpha.square()*norm).clamp_min(0)
            choose=gain>best+1e-12
            best=torch.where(choose,gain,best);alpha_best=torch.where(choose,alpha,alpha_best)
            dy_best=torch.where(choose,torch.full_like(dy_best,float(dy)),dy_best)
            dx_best=torch.where(choose,torch.full_like(dx_best,float(dx)),dx_best)
        useful=(best/error0.clamp_min(1e-12)).clamp(0,1)
        def expand(blocks):
            out=blocks.repeat_interleave(kernel[0],2).repeat_interleave(kernel[1],3).repeat_interleave(kernel[2],4)[...,:z,:h,:w]
            return out.reshape(b,t,blocks.shape[1],z,h,w).permute(0,2,1,3,4,5).contiguous()
        flow=torch.cat((torch.zeros_like(dy_best),dy_best,dx_best),dim=1)
        return {'alpha':expand(alpha_best),'flow':expand(flow),'gain':expand(useful)}


def prior_supervision_loss(aux,prior,target,valid,config):
    if 'gates' in aux:
        from .multi_prior_supervision import multi_prior_supervision_loss
        result=multi_prior_supervision_loss(aux,prior,target,valid,config)
        if 'common_residual' in aux:
            from .native_residual_supervision import residual_supervision
            part=residual_supervision(aux,target,valid);result.update(part)
            result['total']=result['total']+config.get('prior_common_weight',0.)*part['common_loss']+config.get('prior_phase_weight',0.)*part['phase_loss']
        return result
    labels=oracle_targets(aux['base'],prior,target,valid,tuple(config['prior_block']),config['prior_shift'])
    gate_labels=(oracle_targets(aux['base'],aux['warp'],target,valid,tuple(config['prior_block']),0)
                 if config.get('prior_gate_target','ideal_shift')=='current_warp' else labels)
    with torch.autocast(device_type=target.device.type,enabled=False):
        mask=valid.float();alpha=gate_labels['alpha'];gain=gate_labels['gain'];gate=aux['gate'].float();flow=aux['flow'].float();warp=aux['warp'].float()
        gate_weight=mask*(.25+.75*gain); useful=mask*labels['alpha']*labels['gain']
        def weighted(err,weight):return (err*weight).sum()/weight.expand_as(err).sum().clamp_min(1.)
        gate_loss=weighted((gate-alpha).square(),gate_weight)
        scale=max(1,config['prior_shift'])
        flow_loss=weighted(F.smooth_l1_loss(flow/scale,labels['flow']/scale,reduction='none'),useful)
        warp_loss=weighted((warp-target.float()).abs(),useful)
        total=config['prior_gate_weight']*gate_loss+config['prior_flow_weight']*flow_loss+config['prior_warp_weight']*warp_loss
        return {'total':total,'gate_loss':gate_loss,'flow_loss':flow_loss,'warp_loss':warp_loss,
                'oracle_alpha_mean':weighted(alpha,mask),'pred_gate_mean':weighted(gate.detach(),mask),
                'oracle_relative_gain':weighted(gain,mask),'oracle_ideal_alpha_mean':weighted(labels['alpha'],mask)}
