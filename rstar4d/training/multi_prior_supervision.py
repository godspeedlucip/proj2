"""Training-only oracle confidence and displacement targets for PIDA v5."""
from itertools import product
import torch
from torch.nn import functional as F
from ..models.pida_multiref_v5 import neighbor_states


def _box_solution(a,b,c,d,e):
    """Solve the two-band convex box-constrained quadratic exactly."""
    def gain(x,y):return -a*x.square()-2*b*x*y-c*y.square()-2*d*x-2*e*y
    z=torch.zeros_like(a);o=torch.ones_like(a);eps=1e-12
    candidates=[(z,(-e/c.clamp_min(eps)).clamp(0,1)),(o,(-(e+b)/c.clamp_min(eps)).clamp(0,1)),
                ((-d/a.clamp_min(eps)).clamp(0,1),z),((-(d+b)/a.clamp_min(eps)).clamp(0,1),o)]
    det=a*c-b.square();x=(b*e-c*d)/det.clamp_min(eps);y=(b*d-a*e)/det.clamp_min(eps)
    feasible=(det>eps)&(x>=0)&(x<=1)&(y>=0)&(y<=1)
    candidates.extend([(torch.where(feasible,x,z),torch.where(feasible,y,z)),(z,z)])
    values=torch.stack([gain(x,y) for x,y in candidates]);idx=values.argmax(0,keepdim=True)
    def choose(i):return torch.stack([v[i] for v in candidates]).gather(0,idx).squeeze(0)
    return values.gather(0,idx).squeeze(0).clamp_min(0),choose(0),choose(1)


@torch.no_grad()
def multi_oracle_targets(base,references,target,valid,block=(4,16,16),xy=4,zshift=2):
    """Select a useful reference per block and ideal shifts for all references.

    Zero shift computes the best confidence for the actual predicted warps.
    Positive shifts are used only for training-time deformation supervision.
    """
    if base.ndim!=6 or base.shape[1]!=1 or target.shape!=base.shape or valid.shape!=base.shape:
        raise ValueError('Expected B,1,T,Z,Y,X for target and validity')
    b,_,t,z,h,w=base.shape
    if references.shape!=(b,3,t,z,h,w) or min(block)<1 or len(block)!=3 or xy<0 or zshift<0:raise ValueError('Invalid multi-reference oracle geometry')
    kernel=tuple(min(i,j) for i,j in zip(block,(z,h,w)))
    with torch.autocast(device_type=base.device.type,enabled=False):
        def flat(x):return x.detach().float().permute(0,2,1,3,4,5).reshape(b*t,x.shape[1],z,h,w)
        base,refs,gt,mask=[flat(x) for x in (base,references,target,valid)]
        def pool(x):return F.avg_pool3d(x*mask,kernel,stride=kernel,ceil_mode=True,count_include_pad=False)
        err=base-gt;error0=pool(err.square());zero=torch.zeros_like(error0)
        shifts=[(0,0,0)]+[v for v in product(sorted({-zshift,0,zshift}),sorted({-xy,0,xy}),sorted({-xy,0,xy})) if v!=(0,0,0)]
        def optimal(delta,static):
            if not static:
                dot=pool(err*delta);norm=pool(delta.square());alpha=(-dot/norm.clamp_min(1e-12)).clamp(0,1)
                return (-2*alpha*dot-alpha.square()*norm).clamp_min(0),alpha,None
            low=F.avg_pool3d(F.pad(delta,(2,2,2,2,1,1),mode='replicate'),(3,5,5),stride=1);high=delta-low
            return _box_solution(pool(low.square()),pool(low*high),pool(high.square()),pool(err*low),pool(err*high))
        gains=[];alphas=[];flows=[];utility=[]
        for i in range(3):
            ref=refs[:,i:i+1];p=F.pad(ref,(xy,xy,xy,xy,zshift,zshift),mode='replicate') if xy or zshift else ref
            best=zero;alpha=zero;alpha_high=zero;flow=torch.cat((zero,zero,zero),1)
            for dz,dy,dx in shifts:
                moved=p[...,zshift+dz:zshift+dz+z,xy+dy:xy+dy+h,xy+dx:xy+dx+w]
                gain,low,high=optimal(moved-base,i==0);choose=gain>best+1e-12
                best=torch.where(choose,gain,best);alpha=torch.where(choose,low,alpha)
                if high is not None:alpha_high=torch.where(choose,high,alpha_high)
                flow=torch.where(choose,flow.new_tensor([dz,dy,dx]).reshape(1,3,1,1,1),flow)
            gain_ratio=(best/error0.clamp_min(1e-12)).clamp(0,1)
            utility.append(gain_ratio*torch.maximum(alpha,alpha_high));gains.append(best);flows.append(flow)
            alphas.append(torch.cat((alpha,alpha_high),1) if i==0 else alpha)
        gains=torch.cat(gains,1);best,which=gains.max(1,keepdim=True)
        gate=torch.cat([value*(which==i) for i,value in enumerate(alphas)],1)
        def expand(x):
            y=x.repeat_interleave(kernel[0],2).repeat_interleave(kernel[1],3).repeat_interleave(kernel[2],4)[...,:z,:h,:w]
            return y.reshape(b,t,x.shape[1],z,h,w).permute(0,2,1,3,4,5).contiguous()
        return {'gates':expand(gate),'flows':expand(torch.cat(flows,1)),'utility':expand(torch.cat(utility,1)),
                'gain':expand((best/error0.clamp_min(1e-12)).clamp(0,1))}


def multi_prior_supervision_loss(aux,prior,target,valid,config):
    current=multi_oracle_targets(aux['base'],aux['warps'],target,valid,tuple(config['prior_block']),0,0)
    prev,nxt=neighbor_states(aux['base'].detach());refs=torch.cat((prior,prev,nxt),1)
    ideal=multi_oracle_targets(aux['base'],refs,target,valid,tuple(config['prior_block']),config['prior_shift'],config['prior_z_shift'])
    with torch.autocast(device_type=target.device.type,enabled=False):
        mask=valid.float();gates=aux['gates'].float();flows=aux['flows'].float();warps=aux['warps'].float()
        def weighted(e,w):return (e*w).sum()/w.expand_as(e).sum().clamp_min(1.)
        gate_loss=weighted((gates-current['gates']).square(),mask*(.25+.75*current['gain']))
        scale=flows.new_tensor([max(1,config['prior_z_shift']),max(1,config['prior_shift']),max(1,config['prior_shift'])]*3).reshape(1,9,1,1,1,1)
        useful=mask*ideal['utility'];flow_loss=weighted(F.smooth_l1_loss(flows/scale,ideal['flows']/scale,reduction='none'),useful.repeat_interleave(3,1))
        warp_loss=weighted((warps-target.float()).abs(),useful)
        total=config['prior_gate_weight']*gate_loss+config['prior_flow_weight']*flow_loss+config['prior_warp_weight']*warp_loss
        return {'total':total,'gate_loss':gate_loss,'flow_loss':flow_loss,'warp_loss':warp_loss,
                'oracle_alpha_mean':weighted(current['gates'],mask),'pred_gate_mean':weighted(gates.detach(),mask),
                'oracle_relative_gain':weighted(current['gain'],mask),'oracle_ideal_alpha_mean':weighted(ideal['gates'],mask),
                'oracle_static_gate_mean':weighted(current['gates'][:,:2],mask),'oracle_temporal_gate_mean':weighted(current['gates'][:,2:],mask),
                'pred_static_gate_mean':weighted(gates[:,:2].detach(),mask),'pred_temporal_gate_mean':weighted(gates[:,2:].detach(),mask)}
