"""Physically meaningful PIDA transfer using the finest DA's sampling geometry.

The paper's FE/DA/FA path is unchanged at all three scales. In addition, the
finest matching center and modulation-weighted kernel offsets define an
initial displacement for raw-prior image transfer. A learned native-grid
residual displacement and bounded confidence gate provide an explicit,
zero-initialized image correction to RSTAR's reconstruction.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from . import pida_v2
from .pida_da import modulated_sample
from .pida_v2 import PriorAttentionScale,SCALES
from .pida_fa_v3 import PyramidPIDAFA,FeatureAggregation


def centroid_flow(centers,offsets,masks,height,width):
    """Expected (dy,dx) displacement of the original modulated 3x3 samples."""
    n=offsets.shape[0];size=height*width
    with torch.autocast(device_type=offsets.device.type,enabled=False):
        if centers.shape!=(n,size) or offsets.shape!=(n,18,height,width) or masks.shape!=(n,9,height,width):raise ValueError('DA sampling geometry mismatch')
        kernel=offsets.new_tensor([(y,x) for y in (-1,0,1) for x in (-1,0,1)],dtype=torch.float32)
        shifts=offsets.float().reshape(n,9,2,size).permute(0,3,1,2)
        weights=masks.float().reshape(n,9,size).transpose(1,2)
        normalized=weights/weights.sum(-1,keepdim=True).clamp_min(1e-6)
        relative=((shifts+kernel[None,None])*normalized[...,None]).sum(2)
        coords=torch.stack((centers//width,centers%width),dim=-1).float()
        ids=torch.arange(size,device=centers.device);target=torch.stack((ids//width,ids%width),dim=-1).float()
        return (coords+relative-target[None]).transpose(1,2).reshape(n,2,height,width)


def warp_prior(prior,flow):
    """Sample prior on native TZYX grid using (dz,dy,dx) voxel shifts."""
    if prior.ndim!=5:raise ValueError('Prior must be B,T,Z,Y,X')
    b,t,z,h,w=prior.shape
    if flow.shape!=(b,3,t,z,h,w):raise ValueError('Native flow shape differs')
    with torch.autocast(device_type=prior.device.type,enabled=False):
        flow=flow.float();zz,yy,xx=torch.meshgrid(torch.arange(z,device=prior.device,dtype=torch.float32),
            torch.arange(h,device=prior.device,dtype=torch.float32),torch.arange(w,device=prior.device,dtype=torch.float32),indexing='ij')
        grid=torch.stack(((2*(xx+flow[:,2])+1)/w-1,(2*(yy+flow[:,1])+1)/h-1,(2*(zz+flow[:,0])+1)/z-1),dim=-1)
        result=F.grid_sample(prior.float().reshape(b*t,1,z,h,w),grid.reshape(b*t,z,h,w,3),mode='bilinear',padding_mode='border',align_corners=False)
        return result.reshape(b,t,1,z,h,w).permute(0,2,1,3,4,5).contiguous()


class PriorAttentionFlow(PriorAttentionScale):
    def forward(self,target,prior,features):
        q=self.q_encoder(target)+self.q_context(features);k=self.k_encoder(prior)
        v=torch.cat((prior.to(features.dtype),self.v_encoder(prior)),dim=1)
        centers,strength=pida_v2.calibrated_match(q,k,radius=self.radius,temperature=self.temperature,
            sigma=self.sigma,query_chunk_size=self.query_chunk_size)
        coarse=v.flatten(2).gather(2,centers.unsqueeze(1).expand(-1,v.shape[1],-1)).reshape_as(v)
        context=torch.cat((coarse,features),dim=1);offsets=self.offset_scale*self.offset(context).tanh();masks=self.mask(context).sigmoid()
        result=modulated_sample(v,centers,offsets,masks,self.kernel);n,_,h,w=result.shape
        aligned=(result.float()*strength.reshape(n,1,h,w)).to(result.dtype)
        flow=centroid_flow(centers,offsets,masks,h,w)
        geometry=torch.cat((flow,strength.reshape(n,1,h,w)),dim=1).to(aligned.dtype)
        return aligned,geometry


class PriorScaleFAFlow(nn.Module):
    def __init__(self,spec,temperature,query_chunk_size):
        super().__init__();self.da=PriorAttentionFlow(spec,temperature,query_chunk_size);self.fa=FeatureAggregation(spec[1],spec[2])
    def forward(self,target,prior,features):
        a,g=self.da(target,prior,features)
        return self.fa(features,a),torch.cat((a,g),dim=1)


class PriorFlowRefiner(nn.Module):
    """Native-resolution image-space fusion with DA-informed deformable warp."""
    def __init__(self,channels=8,hidden=12):
        super().__init__()
        from .official_stage2 import convwithactivation4DRSTAR
        self.channels=channels;self.hidden=hidden
        self.enc=convwithactivation4DRSTAR(channels+6,hidden)
        self.refine=convwithactivation4DRSTAR(hidden,hidden)
        self.out=convwithactivation4DRSTAR(hidden,1,ifrelu=0)
        self.motion_gate=nn.Conv3d(hidden,4,1)
        nn.init.zeros_(self.motion_gate.weight);nn.init.zeros_(self.motion_gate.bias)
        for name in ('conv1_2','conv2_2','conv3_2'):
            part=getattr(self.out,name);nn.init.zeros_(part.weight);nn.init.zeros_(part.bias)

    def forward(self,source,prediction,aligned,return_aux=False):
        b,c,t,d,h,w=aligned.shape
        if c!=self.channels+3:raise ValueError('Finest PIDA geometry channels missing')
        z,y,x=prediction.shape[-3:]
        full=F.interpolate(aligned.reshape(b,c*t,d,h,w),size=(z,y,x),mode='trilinear',align_corners=False).reshape(b,c,t,z,y,x)
        texture=full[:,:self.channels];motion=full[:,self.channels:self.channels+2];confidence=full[:,self.channels+2:]
        features=torch.cat((prediction,source,6*texture,motion/4,10*confidence),dim=1).contiguous()
        h=self.enc(features);h=self.refine(h)+h
        head=self.motion_gate(h.permute(0,2,1,3,4,5).reshape(b*t,self.hidden,z,y,x)).reshape(b,t,4,z,y,x).permute(0,2,1,3,4,5)
        residual_flow=head[:,:3].tanh();flow=torch.cat((2*residual_flow[:,:1],motion+4*residual_flow[:,1:]),dim=1)
        # Zero initialized signed gate preserves the parent exactly. The raw
        # warped prior retains intensity units (confidence modulates blending,
        # never the absolute attenuation itself).
        gate=head[:,3:4].float().tanh();warped=warp_prior(source[:,1],flow)
        correction=(gate*(warped-prediction.float())).to(prediction.dtype)
        output=prediction+correction+self.out(h.contiguous())
        return (output,prediction,gate,flow,warped) if return_aux else output


class PyramidPIDAFlow(PyramidPIDAFA):
    version=4
    fusion='feature_residual_prior_flow'
    def __init__(self,temperature=12.,query_chunk_size=256,plane_batch_size=4):
        super().__init__(temperature,query_chunk_size,plane_batch_size)
        self.scales['1']=PriorScaleFAFlow(SCALES[-1],temperature,query_chunk_size)
        self.output_refiner=PriorFlowRefiner()

    def refine_output(self,source,prediction,aligned,return_aux=False):
        if self.training and torch.is_grad_enabled():
            result=checkpoint(self.output_refiner,source,prediction,aligned,return_aux,use_reentrant=False,preserve_rng_state=False)
        else:
            result=self.output_refiner(source,prediction,aligned,return_aux)
        if return_aux:
            out,base,gate,flow,warp=result
            return out,{'base':base,'gate':gate,'flow':flow,'warp':warp}
        return result
