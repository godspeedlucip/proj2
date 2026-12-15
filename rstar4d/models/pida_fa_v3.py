"""PIDA FE–DA–FA extension: paper Eq. 9 local-window feature aggregation.

The existing v2 DA and reference encoders are preserved. Two spatial window
attention blocks (regular and shifted) follow a learned convolutional fusion.
A separate zero-initialized full-resolution 4D output aggregation is a host
adaptation to recover Z detail discarded by RSTAR's first downsampling.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .pida_v2 import PriorAttentionScale, SCALES


class WindowBlock(nn.Module):
    """Pre-norm window attention, shifted by padding rather than circular wrap.

    Padding keys are masked. Non-cyclic shifts avoid accidental attention across
    crop boundaries, useful for tiled medical-image restoration.
    """
    def __init__(self, channels, heads, window=8, shift=0):
        super().__init__()
        if channels%heads or not 0<=shift<window: raise ValueError('Invalid window attention shape')
        self.channels=channels; self.heads=heads; self.window=window; self.shift=shift
        self.norm1=nn.LayerNorm(channels); self.qkv=nn.Linear(channels,3*channels)
        self.proj=nn.Linear(channels,channels)
        self.norm2=nn.LayerNorm(channels)
        self.mlp=nn.Sequential(nn.Linear(channels,2*channels),nn.GELU(),nn.Linear(2*channels,channels))

    def _attention(self, x):
        b,h,w,c=x.shape; ws=self.window; s=self.shift
        hp=((h+s+ws-1)//ws)*ws; wp=((w+s+ws-1)//ws)*ws
        padded=F.pad(x.permute(0,3,1,2),(s,wp-w-s,s,hp-h-s)).permute(0,2,3,1)
        nh,nw=hp//ws,wp//ws
        windows=padded.reshape(b,nh,ws,nw,ws,c).permute(0,1,3,2,4,5).reshape(-1,ws*ws,c)
        q,k,v=self.qkv(windows).reshape(-1,ws*ws,3,self.heads,c//self.heads).permute(2,0,3,1,4).unbind(0)
        mask=None
        if s or hp!=h or wp!=w:
            valid=torch.zeros((hp,wp),dtype=torch.bool,device=x.device);valid[s:s+h,s:s+w]=True
            valid=valid.reshape(nh,ws,nw,ws).permute(0,2,1,3).reshape(nh*nw,ws*ws)
            mask=valid[None].expand(b,-1,-1).reshape(-1,1,1,ws*ws)
        output=F.scaled_dot_product_attention(q,k,v,attn_mask=mask,dropout_p=0.)
        output=self.proj(output.transpose(1,2).reshape(-1,ws*ws,c))
        merged=output.reshape(b,nh,nw,ws,ws,c).permute(0,1,3,2,4,5).reshape(b,hp,wp,c)
        return merged[:,s:s+h,s:s+w]

    def forward(self, features):
        x=features.permute(0,2,3,1)
        x=x+self._attention(self.norm1(x))
        x=x+self.mlp(self.norm2(x))
        return x.permute(0,3,1,2).contiguous()


class FeatureAggregation(nn.Module):
    """Paper Eq. 9: convolutional feature fusion, W/SW attention, residual F."""
    def __init__(self, channels, da_channels):
        super().__init__()
        width=min(channels,32)
        self.mix=nn.Conv2d(channels+da_channels,width,3,padding=1)
        # Initial FA projection can see the weaker DA response without altering
        # the actual paper confidence gate or the parent's initial output.
        with torch.no_grad(): self.mix.weight[:,channels:].mul_(6.)
        self.window1=WindowBlock(width,4 if width>=24 else 2,8,0)
        self.window2=WindowBlock(width,4 if width>=24 else 2,8,4)
        self.output=nn.Conv2d(width,channels,1)
        nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)

    def forward(self, features, aligned):
        mixed=self.mix(torch.cat((features,aligned),dim=1))
        return features+self.output(self.window2(self.window1(mixed)))


class PriorScaleFA(nn.Module):
    def __init__(self,spec,temperature,query_chunk_size):
        super().__init__()
        self.da=PriorAttentionScale(spec,temperature,query_chunk_size)
        self.fa=FeatureAggregation(spec[1],spec[2])

    def forward(self,target,prior,features):
        aligned=self.da(target,prior,features)
        return self.fa(features,aligned),aligned


class OutputRefiner(nn.Module):
    """Recover fine Z structure using full-resolution paired input and aligned A."""
    def __init__(self, channels=8, hidden=12):
        super().__init__()
        from .official_stage2 import convwithactivation4DRSTAR
        self.enc=convwithactivation4DRSTAR(channels+3,hidden)
        self.refine=convwithactivation4DRSTAR(hidden,hidden)
        self.out=convwithactivation4DRSTAR(hidden,1,ifrelu=0)
        for name in ('conv1_2','conv2_2','conv3_2'):
            part=getattr(self.out,name)
            nn.init.zeros_(part.weight);nn.init.zeros_(part.bias)

    def forward(self,source,prediction,aligned):
        b,c,t,z,h,w=aligned.shape
        # Z upsampling to the reconstruction grid; RSTAR's input stays available
        # at native Z resolution. Preserve all temporal positions.
        full=F.interpolate(aligned.reshape(b,c*t,z,h,w),size=prediction.shape[-3:],mode='trilinear',align_corners=False)
        full=full.reshape(b,c,t,*prediction.shape[-3:])
        h=self.enc(torch.cat((prediction,source,6.*full),dim=1).contiguous())
        h=self.refine(h)+h
        return prediction+self.out(h.contiguous())


class PyramidPIDAFA(nn.Module):
    version=3
    fusion='feature_residual'

    def __init__(self,temperature=12.,query_chunk_size=256,plane_batch_size=4):
        super().__init__()
        self.query_chunk_size=query_chunk_size;self.plane_batch_size=plane_batch_size
        self.scales=nn.ModuleDict({str(spec[0]):PriorScaleFA(spec,temperature,query_chunk_size) for spec in SCALES})
        self.output_refiner=OutputRefiner()

    def forward_scale(self,source,features,scale):
        block=self.scales[str(scale)]
        b,c,t,z,h,w=features.shape
        target=F.avg_pool3d(source[:,0],(2,scale,scale))
        prior=F.avg_pool3d(source[:,1,0:1],(2,scale,scale)).expand(-1,t,-1,-1,-1)
        if target.shape!=(b,t,z,h,w) or prior.shape!=target.shape: raise ValueError('PIDA FA scale mismatch')
        targets=target.reshape(-1,1,h,w);priors=prior.reshape(-1,1,h,w)
        fs=features.permute(0,2,3,1,4,5).reshape(-1,c,h,w)
        block.da.query_chunk_size=self.query_chunk_size
        group=self.plane_batch_size or len(fs); ckpt=self.training and torch.is_grad_enabled()
        fused,alignment=[],[]
        for items in zip(targets.split(group),priors.split(group),fs.split(group)):
            out,aligned=checkpoint(block,*items,use_reentrant=False,preserve_rng_state=False) if ckpt else block(*items)
            fused.append(out);alignment.append(aligned)
        def volume(values,channels):
            return torch.cat(values).reshape(b,t,z,channels,h,w).permute(0,3,1,2,4,5).contiguous()
        return volume(fused,c),volume(alignment,alignment[0].shape[1])

    def refine_output(self,source,prediction,aligned):
        if self.training and torch.is_grad_enabled():
            return checkpoint(self.output_refiner,source,prediction,aligned,use_reentrant=False,preserve_rng_state=False)
        return self.output_refiner(source,prediction,aligned)
