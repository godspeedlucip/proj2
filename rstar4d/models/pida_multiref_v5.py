"""PIDA v5: paper FE/DA/FA plus native 3D multi-reference alignment.

All references are available at inference: the static image and adjacent
RSTAR+STAM estimates. The original multiscale deformable attention is retained.
"""
import copy
from itertools import product
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .pida_flow_v4 import PyramidPIDAFlow,warp_prior


def neighbor_states(x):
    """Ordered phase states: replicate endpoints, never wrap."""
    if x.ndim!=6 or x.shape[2]<2:raise ValueError('Expected B,C,T,Z,Y,X ordered states')
    return torch.cat((x[:,:,:1],x[:,:,:-1]),2),torch.cat((x[:,:,1:],x[:,:,-1:]),2)


def lowpass_volume(x):
    b,c,t,z,y,w=x.shape
    with torch.autocast(device_type=x.device.type,enabled=False):
        flat=x.float().permute(0,2,1,3,4,5).reshape(b*t,c,z,y,w)
        return F.avg_pool3d(F.pad(flat,(2,2,2,2,1,1),mode='replicate'),(3,5,5),stride=1).reshape(b,t,c,z,y,w).permute(0,2,1,3,4,5).contiguous()


def bounded_gates(logits):
    if logits.shape[1]!=4:raise ValueError('Expected static low/high and previous/next logits')
    signed=logits.float().tanh()
    # Forward is nonnegative and exactly zero at initialization. A
    # straight-through clamp lets the confidence loss recover temporarily
    # negative logits instead of permanently disabling a reference.
    alpha=signed+(signed.clamp_min(0)-signed).detach()
    # For either frequency band, the sum of reference weights is <= 1.
    norm=(alpha[:,:2].amax(1,keepdim=True)+alpha[:,2:].sum(1,keepdim=True)).clamp_min(1)
    return alpha/norm


class NativeReferenceMatcher(nn.Module):
    """Differentiable local cosine matching over a coarse native 3D grid."""
    def __init__(self,channels=8,temperature=8.,stride=(2,4,4)):
        super().__init__();self.channels=channels;self.temperature=temperature;self.stride=stride
        self.q=nn.Sequential(nn.Conv3d(1,channels,3,padding=1),nn.LeakyReLU(.1),nn.Conv3d(channels,channels,3,padding=1))
        self.k=copy.deepcopy(self.q)

    def forward(self,target,reference):
        if target.shape!=reference.shape or target.ndim!=6 or target.shape[1]!=1:raise ValueError('Native DA requires matching B,1,T,Z,Y,X')
        b,_,t,z,y,w=target.shape;spatial=(z,y,w);stride=tuple(min(a,b) for a,b in zip(self.stride,spatial))
        def features(x,enc):
            x=F.avg_pool3d(x.transpose(1,2).reshape(b*t,1,z,y,w),stride,stride=stride,ceil_mode=True,count_include_pad=False)
            return enc(x)
        fq,fk=features(target,self.q),features(reference,self.k);d,h,v=fq.shape[-3:]
        with torch.autocast(device_type=target.device.type,enabled=False):
            q=F.normalize(fq.float(),dim=1,eps=1e-6);k=F.normalize(fk.float(),dim=1,eps=1e-6)
            kp=F.pad(k,(1,1,1,1,1,1),mode='replicate');scores=[];shifts=list(product((-1,0,1),repeat=3))
            for dz,dy,dx in shifts:
                key=kp[...,1+dz:1+dz+d,1+dy:1+dy+h,1+dx:1+dx+v]
                scores.append((q*key).sum(1)*self.temperature-(dz*dz+dy*dy+dx*dx)/2.)
            p=torch.stack(scores,1).softmax(1)
            xyz=p.new_tensor([(a*stride[0],b*stride[1],c*stride[2]) for a,b,c in shifts])
            flow=torch.einsum('nkzyx,kc->nczyx',p,xyz);confidence=p.amax(1,keepdim=True)
            def native(a):return F.interpolate(a,size=spatial,mode='trilinear',align_corners=False).reshape(b,t,a.shape[1],z,y,w).permute(0,2,1,3,4,5).contiguous()
            return native(flow),native(confidence)


class MultiReferenceRefiner(nn.Module):
    """Offset refinement, actual-warp confidence, and band-adaptive FA."""
    def __init__(self,channels=8,hidden=16):
        super().__init__();self.channels=channels;self.hidden=hidden
        from .official_stage2 import convwithactivation4DRSTAR
        self.matcher=NativeReferenceMatcher()
        self.enc=convwithactivation4DRSTAR(channels+22,hidden)
        self.refine=convwithactivation4DRSTAR(hidden,hidden)
        self.offset=nn.Conv3d(hidden,9,1)
        self.gate_context=convwithactivation4DRSTAR(hidden+8,hidden)
        self.gate=nn.Conv3d(hidden,4,1)
        self.out=convwithactivation4DRSTAR(hidden,1,ifrelu=0)
        for module in (self.offset,self.gate):nn.init.zeros_(module.weight);nn.init.zeros_(module.bias)
        for name in ('conv1_2','conv2_2','conv3_2'):
            part=getattr(self.out,name);nn.init.zeros_(part.weight);nn.init.zeros_(part.bias)

    def components(self,source,prediction,aligned):
        b,c,t,d,h,w=aligned.shape
        if c!=self.channels+3:raise ValueError('Expected fine DA texture and geometry')
        z,y,x=prediction.shape[-3:]
        full=F.interpolate(aligned.reshape(b,c*t,d,h,w),size=(z,y,x),mode='trilinear',align_corners=False).reshape(b,c,t,z,y,x)
        texture=full[:,:self.channels];motion=full[:,self.channels:self.channels+2];confidence=full[:,self.channels+2:]
        prev,nxt=neighbor_states(prediction.detach());prev_fdk,nxt_fdk=neighbor_states(source[:,:1]);refs=(source[:,1:2],prev,nxt)
        flow_list=[];confidence_list=[]
        for r in refs:
            f,c=self.matcher(prediction,r);flow_list.append(f);confidence_list.append(c)
        coarse=torch.cat(flow_list,1);reference_conf=torch.cat(confidence_list,1)
        features=torch.cat((prediction,source,6*texture,motion/4,10*confidence,prev,nxt,coarse/4,10*reference_conf,prev_fdk,nxt_fdk),1).to(prediction.dtype).contiguous()
        h=self.enc(features);h=self.refine(h)+h
        def head(layer,feat):return layer(feat.permute(0,2,1,3,4,5).reshape(b*t,feat.shape[1],z,y,x)).reshape(b,t,-1,z,y,x).permute(0,2,1,3,4,5).contiguous()
        scale=coarse.new_tensor([2,4,4]*3).reshape(1,9,1,1,1,1);flows=coarse+scale*head(self.offset,h).float().tanh()
        warps=torch.cat([warp_prior(ref[:,0],flows[:,3*i:3*i+3]) for i,ref in enumerate(refs)],1)
        delta=warps-prediction.float();low=lowpass_volume(delta[:,:1]);high=delta[:,:1]-low
        g=self.gate_context(torch.cat((h,warps,delta,low,high),1).to(h.dtype).contiguous())
        gates=bounded_gates(head(self.gate,g))
        blended=gates[:,:1]*low+gates[:,1:2]*high+(gates[:,2:]*delta[:,1:]).sum(1,keepdim=True)
        return g,gates,flows,warps,blended

    def forward(self,source,prediction,aligned,return_aux=False):
        g,gates,flows,warps,blended=self.components(source,prediction,aligned)
        out=prediction+blended.to(prediction.dtype)+self.out(g.contiguous())
        return (out,prediction,gates,flows,warps) if return_aux else out


class PyramidPIDAMultiRef(PyramidPIDAFlow):
    version=5
    fusion='feature_residual_multiref'
    def __init__(self,temperature=12.,query_chunk_size=256,plane_batch_size=4):
        super().__init__(temperature,query_chunk_size,plane_batch_size)
        self.output_refiner=MultiReferenceRefiner()

    def refine_output(self,source,prediction,aligned,return_aux=False):
        if self.training and torch.is_grad_enabled():
            result=checkpoint(self.output_refiner,source,prediction,aligned,return_aux,use_reentrant=False,preserve_rng_state=False)
        else:result=self.output_refiner(source,prediction,aligned,return_aux)
        if return_aux:
            out,base,gates,flows,warps=result
            return out,{'base':base,'gates':gates,'flows':flows,'warps':warps}
        return result
