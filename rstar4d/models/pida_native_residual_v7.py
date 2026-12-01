"""V6 signal-stabilized native residual branches; upstream PIDA is unchanged."""
import math
from torch import nn
from .pida_native_residual_v6 import NativeResidualUNet,DualNativeCommonUNet,PyramidPIDANativeResidual,_zero_head


def _conv(a,b,k=3,stride=1):
    layer=nn.Conv3d(a,b,k,padding=k//2,stride=stride,bias=False)
    nn.init.kaiming_normal_(layer.weight,a=.1,mode='fan_in',nonlinearity='leaky_relu')
    return layer


def _norm(ch):return nn.GroupNorm(math.gcd(8,ch),ch)


class ResidualFeatureBlock(nn.Module):
    """He-initialized pre-head feature path with non-vanishing skip gradient."""
    def __init__(self,a,b):
        super().__init__();self.conv1=_conv(a,b);self.norm1=_norm(b);self.conv2=_conv(b,b);self.norm2=_norm(b)
        self.skip=nn.Identity() if a==b else nn.Sequential(_conv(a,b,k=1),_norm(b));self.act=nn.LeakyReLU(.1,inplace=False)

    def forward(self,x):
        change=self.norm2(self.conv2(self.act(self.norm1(self.conv1(x)))))
        return self.act(self.skip(x)+change)


def _down(a,b):
    return nn.Sequential(_conv(a,b,stride=(1,2,2)),_norm(b),nn.LeakyReLU(.1,inplace=False),ResidualFeatureBlock(b,b))


class NormalizedNativeResidualUNet(NativeResidualUNet):
    def __init__(self,in_ch,widths=(16,24,40)):
        nn.Module.__init__(self);a,b,c=widths
        self.stem=ResidualFeatureBlock(in_ch,a);self.downs=nn.ModuleList((_down(a,b),_down(b,c)))
        self.up2=ResidualFeatureBlock(c+b,b);self.up1=ResidualFeatureBlock(b+a,a);self.head=_zero_head(a)


class NormalizedDualCommonUNet(DualNativeCommonUNet):
    def __init__(self,target_ch,prior_ch,widths=(16,32,48)):
        nn.Module.__init__(self);a,b,c=widths
        self.target_stem=ResidualFeatureBlock(target_ch,a);self.prior_stem=ResidualFeatureBlock(prior_ch,a)
        self.target_down=nn.ModuleList((_down(a,b),_down(b,c)));self.prior_down=nn.ModuleList((_down(a,b),_down(b,c)))
        self.fusion=nn.ModuleList(ResidualFeatureBlock(2*k,k) for k in widths)
        self.up2=ResidualFeatureBlock(c+b,b);self.up1=ResidualFeatureBlock(b+a,a);self.head=_zero_head(a)


class PyramidPIDANormalizedResidual(PyramidPIDANativeResidual):
    version=7
    fusion='feature_residual_multiref_native_common_phase_norm'
    def __init__(self,temperature=12.,query_chunk_size=256,plane_batch_size=4):
        super().__init__(temperature,query_chunk_size,plane_batch_size)
        # Preserve every V6/PIDA parameter initialized before these two branches.
        ref=self.output_refiner;ref.common_net=NormalizedDualCommonUNet(4,ref.hidden+5);ref.phase_net=NormalizedNativeResidualUNet(ref.hidden+14)
