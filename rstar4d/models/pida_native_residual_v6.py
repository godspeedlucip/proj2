"""Prior-guided common and phase residuals with no Z downsampling."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .pida_multiref_v5 import MultiReferenceRefiner,PyramidPIDAMultiRef


def _block(in_ch,out_ch):
    return nn.Sequential(nn.Conv3d(in_ch,out_ch,3,padding=1),nn.LeakyReLU(.1,inplace=False),
                         nn.Conv3d(out_ch,out_ch,3,padding=1),nn.LeakyReLU(.1,inplace=False))


def _down(in_ch,out_ch):
    return nn.Sequential(nn.Conv3d(in_ch,out_ch,3,stride=(1,2,2),padding=1),nn.LeakyReLU(.1,inplace=False),_block(out_ch,out_ch))


def _zero_head(ch):
    layer=nn.Conv3d(ch,1,1);nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias);return layer


def _up(x,skip,block):
    return block(torch.cat((F.interpolate(x,size=skip.shape[-3:],mode='trilinear',align_corners=False),skip),1))


class NativeResidualUNet(nn.Module):
    """XY-only feature pyramid; every activation retains the input Z grid."""
    def __init__(self,in_ch,widths=(16,24,40)):
        super().__init__();a,b,c=widths
        self.stem=_block(in_ch,a);self.downs=nn.ModuleList((_down(a,b),_down(b,c)))
        self.up2=_block(c+b,b);self.up1=_block(b+a,a);self.head=_zero_head(a)

    def forward(self,x):
        a=self.stem(x);b=self.downs[0](a);c=self.downs[1](b)
        return .5*self.head(_up(_up(c,b,self.up2),a,self.up1)).float().tanh()


class DualNativeCommonUNet(nn.Module):
    """Independent target and aligned-prior FE, scale-wise FA and native decoder."""
    def __init__(self,target_ch,prior_ch,widths=(16,32,48)):
        super().__init__();a,b,c=widths
        self.target_stem=_block(target_ch,a);self.prior_stem=_block(prior_ch,a)
        self.target_down=nn.ModuleList((_down(a,b),_down(b,c)))
        self.prior_down=nn.ModuleList((_down(a,b),_down(b,c)))
        self.fusion=nn.ModuleList(_block(2*k,k) for k in widths)
        self.up2=_block(c+b,b);self.up1=_block(b+a,a);self.head=_zero_head(a)

    def forward(self,target,prior):
        a=self.target_stem(target);p=self.prior_stem(prior);fused=[a+self.fusion[0](torch.cat((a,p),1))]
        for i in range(2):
            a=self.target_down[i](a);p=self.prior_down[i](p);fused.append(a+self.fusion[i+1](torch.cat((a,p),1)))
        return .5*self.head(_up(_up(fused[2],fused[1],self.up2),fused[0],self.up1)).float().tanh()


class NativeSharedResidualRefiner(MultiReferenceRefiner):
    def __init__(self,channels=8,hidden=16):
        super().__init__(channels,hidden)
        # The previous two-layer image residual is replaced by explicit
        # common and phase-varying native-resolution reconstruction paths.
        self.out=nn.Identity()
        self.common_net=DualNativeCommonUNet(4,hidden+5)
        self.phase_net=NativeResidualUNet(hidden+14)

    def forward(self,source,prediction,aligned,return_aux=False):
        g,gates,flows,warps,blended=self.components(source,prediction,aligned)
        pre=prediction.float()+blended
        b,_,t,z,y,x=pre.shape
        def meanstd(v):
            vf=v.float();m=vf.mean(2);s=(vf.var(2,unbiased=False)+1e-6).sqrt();return m,s
        pred_mean,pred_std=meanstd(pre);fdk_mean,fdk_std=meanstd(source[:,:1]);warp_mean,warp_std=meanstd(warps[:,:1])
        common_target=torch.cat((pred_mean,pred_std,fdk_mean,fdk_std),1).to(g.dtype)
        common_prior=torch.cat((source[:,1,:1],warp_mean,warp_std,gates[:,:2].mean(2),g.mean(2)),1).to(g.dtype)
        # source[:,1,:1] gives one static-prior channel on B,1,Z,Y,X.
        common=self.common_net(common_target,common_prior)
        def repeat(v):return v.unsqueeze(2).expand(-1,-1,t,-1,-1,-1)
        shared=repeat(common)
        phase_input=torch.cat((g,pre,source,warps,gates,repeat(pred_mean),shared,
                               pre-repeat(pred_mean),source[:,:1]-repeat(fdk_mean)),1).to(g.dtype)
        flat=phase_input.permute(0,2,1,3,4,5).reshape(b*t,phase_input.shape[1],z,y,x)
        raw=self.phase_net(flat).reshape(b,t,1,z,y,x).permute(0,2,1,3,4,5)
        phase=raw-raw.mean(2,keepdim=True)
        out=(pre+shared+phase).to(prediction.dtype)
        return (out,prediction,gates,flows,warps,pre,shared.contiguous(),phase.contiguous()) if return_aux else out


class PyramidPIDANativeResidual(PyramidPIDAMultiRef):
    version=6
    fusion='feature_residual_multiref_native_common_phase'
    def __init__(self,temperature=12.,query_chunk_size=256,plane_batch_size=4):
        super().__init__(temperature,query_chunk_size,plane_batch_size);self.output_refiner=NativeSharedResidualRefiner()

    def refine_output(self,source,prediction,aligned,return_aux=False):
        if self.training and torch.is_grad_enabled():
            result=checkpoint(self.output_refiner,source,prediction,aligned,return_aux,use_reentrant=False,preserve_rng_state=False)
        else:result=self.output_refiner(source,prediction,aligned,return_aux)
        if return_aux:
            out,base,gates,flows,warps,pre,shared,phase=result
            return out,{'base':base,'gates':gates,'flows':flows,'warps':warps,'pre_residual':pre,
                        'common_residual':shared,'phase_residual':phase}
        return result
