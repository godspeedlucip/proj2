"""Model classes from official Training_Tetris2.ipynb (cells 8-11) with optional STAM insertion.
Authors: Ziheng Deng and Jun Zhao. See provenance.json for source SHA256.
"""
import torch
from torch import nn
import torch.nn.functional as F

class convwithactivation(nn.Module):
    # Spatial downsampling layer
    def __init__(self,in_ch,out_ch,kernel_size=[3,3,3],padding=[1,1,1],stride=[1,1,1],padding_mode='zeros'):
        super(convwithactivation,self).__init__()
        # XY downsamapling
        self.conv1=nn.Conv3d(in_ch,out_ch,[1,kernel_size[1],kernel_size[2]],[1,stride[1],stride[2]],[0,padding[1],padding[2]],padding_mode=padding_mode)
        # Z downsampling
        self.conv2=nn.Conv3d(out_ch,out_ch,[1,kernel_size[0],1],[1,stride[0],1],[0,padding[0],0],padding_mode='replicate')
        self.lrelu=nn.LeakyReLU(0.2, inplace=True)
        self.stride=stride
        self.out_ch=out_ch

    def forward(self,x):
        [B,C,T,Z,Y,X]=x.shape
        x = x.view(B,C,T*Z,Y,X)
        x = self.conv1(x)
        x = x.view(B,self.out_ch,T,Z,-1)
        x = self.conv2(x)
        x = self.lrelu(x)
        x = x.view(B,self.out_ch,T,Z//self.stride[0],Y//self.stride[1],X//self.stride[2])
        return x

class convwithactivation4DRSTAR(nn.Module):
    # separable 4D convolution
    def __init__(self,in_ch,out_ch,kernel_size=[3,3,3,3],padding=[1,1,1,1],stride=[1,1,1,1],ifrelu=1):
        super(convwithactivation4DRSTAR,self).__init__()
        # XY conv，TZ*Y*X
        self.conv1=nn.Conv3d(int(1*in_ch),int(1*out_ch),[1,kernel_size[2],kernel_size[3]],[1,stride[2],stride[3]],[0,padding[2],padding[3]])
        # Z conv，T*Z*YX
        self.conv2=nn.Conv3d(int(1*in_ch),int(1*out_ch),[1,kernel_size[1],1],[1,stride[1],1],[0,padding[1],0],padding_mode='replicate')
        # T conv，T*Z*YX
        self.conv3=nn.Conv3d(int(1*in_ch),int(1*out_ch),[kernel_size[0],1,1],[stride[0],1,1],[padding[0],0,0],padding_mode='circular')

        # XY conv，TZ*Y*X
        self.conv1_2=nn.Conv3d(int(1*out_ch),int(1*out_ch),[1,kernel_size[2],kernel_size[3]],[1,stride[2],stride[3]],[0,padding[2],padding[3]])
        # Z conv，T*Z*YX
        self.conv2_2=nn.Conv3d(int(1*out_ch),int(1*out_ch),[1,kernel_size[1],1],[1,stride[1],1],[0,padding[1],0],padding_mode='replicate')
        # T conv，T*Z*YX
        self.conv3_2=nn.Conv3d(int(1*out_ch),int(1*out_ch),[kernel_size[0],1,1],[stride[0],1,1],[padding[0],0,0],padding_mode='circular')

        self.lrelu1=nn.LeakyReLU(0.2, inplace=True)
        self.in_ch=in_ch
        self.out_ch=out_ch
        self.ifrelu=ifrelu

    def forward(self,x):
        [B,C,T,Z,Y,X]=x.shape
        x = self.conv1(x.view(B,C,T*Z,Y,X)).view(B,self.out_ch,T,Z,-1)+self.conv2(x.view(B,C,T,Z,-1))+self.conv3(x.view(B,C,T,Z,-1))
        x = self.conv1_2(x.view(B,self.out_ch,T*Z,Y,X)).view(B,self.out_ch,T,Z,-1)+self.conv2_2(x)+self.conv3_2(x)

        if(self.ifrelu==1):
            x = self.lrelu1(x)
        x = x.view(B,self.out_ch,T,Z,Y,X)
        return x

class upconvwithactivation(nn.Module):
    # Spatial upsampling
    def __init__(self,in_ch,out_ch,kernel_size=[3,3,3,3],padding=[1,1,1,1],stride=[1,1,1,1],scale_factor=[1,2,2,2],ifrelu=1):
        super(upconvwithactivation,self).__init__()
        self.scale_factor=scale_factor
        self.conv=convwithactivation4DRSTAR(in_ch,out_ch,kernel_size,padding,stride,ifrelu)
    def forward(self,x):
        [B,C,T,Z,Y,X]=x.shape
        x = x.view(B,C*T,Z,Y,X)
        x = F.interpolate(x,scale_factor=self.scale_factor[1:],mode='nearest')
        x = x.view(B,C,T,Z*self.scale_factor[1],Y*self.scale_factor[2],X*self.scale_factor[3])
        x = self.conv(x)
        return x

class myUNet(nn.Module):
    def __init__(self):
        super(myUNet,self).__init__()
        self.stam = None
        self.pida_da = None
        cnum=16
        self.conv1=convwithactivation(2,cnum,kernel_size=[3,3,3],padding=[1,1,1],stride=[2,1,1],padding_mode='zeros')
        self.conv1_2=convwithactivation4DRSTAR(cnum,cnum,kernel_size=[3,3,3,3],padding=[1,1,1,1],stride=[1,1,1,1])
        self.conv1_3=convwithactivation4DRSTAR(cnum,cnum,kernel_size=[3,3,3,3],padding=[1,1,1,1],stride=[1,1,1,1])

        self.conv2=convwithactivation(cnum,2*cnum,kernel_size=[3,3,3],padding=[1,1,1],stride=[1,2,2],padding_mode='zeros')
        self.conv2_2=convwithactivation4DRSTAR(2*cnum,2*cnum,kernel_size=[3,3,3,3],padding=[1,1,1,1],stride=[1,1,1,1])
        self.conv2_3=convwithactivation4DRSTAR(2*cnum,2*cnum,kernel_size=[3,3,3,3],padding=[1,1,1,1],stride=[1,1,1,1])

        self.conv3=convwithactivation(2*cnum,4*cnum,kernel_size=[3,3,3],padding=[1,1,1],stride=[1,2,2],padding_mode='zeros')
        self.conv3_2=convwithactivation4DRSTAR(4*cnum,4*cnum,kernel_size=[3,3,3,3],padding=[1,1,1,1],stride=[1,1,1,1])
        self.conv3_3=convwithactivation4DRSTAR(4*cnum,4*cnum,kernel_size=[3,3,3,3],padding=[1,1,1,1],stride=[1,1,1,1])

        self.conv4=convwithactivation(4*cnum,8*cnum,kernel_size=[3,3,3],padding=[1,1,1],stride=[1,2,2],padding_mode='zeros')
        self.conv4_2=convwithactivation4DRSTAR(8*cnum,8*cnum,kernel_size=[3,3,3,3],padding=[1,1,1,1],stride=[1,1,1,1])
        self.conv4_3=convwithactivation4DRSTAR(8*cnum,8*cnum,kernel_size=[3,3,3,3],padding=[1,1,1,1],stride=[1,1,1,1])

        self.conv5=upconvwithactivation(8*cnum,4*cnum,kernel_size=[3,3,3,3],stride=[1,1,1,1],padding=[1,1,1,1],scale_factor=[1,1,2,2])
        self.conv5_2=convwithactivation4DRSTAR(8*cnum,4*cnum,kernel_size=[3,3,3,3],padding=[1,1,1,1],stride=[1,1,1,1])
        self.conv5_3=convwithactivation4DRSTAR(4*cnum,4*cnum,kernel_size=[3,3,3,3],padding=[1,1,1,1],stride=[1,1,1,1])

        self.conv6=upconvwithactivation(4*cnum,2*cnum,kernel_size=[3,3,3,3],stride=[1,1,1,1],padding=[1,1,1,1],scale_factor=[1,1,2,2])
        self.conv6_2=convwithactivation4DRSTAR(4*cnum,2*cnum,kernel_size=[3,3,3,3],padding=[1,1,1,1],stride=[1,1,1,1])
        self.conv6_3=convwithactivation4DRSTAR(2*cnum,2*cnum,kernel_size=[3,3,3,3],padding=[1,1,1,1],stride=[1,1,1,1])

        self.conv7=upconvwithactivation(2*cnum,1*cnum,kernel_size=[3,3,3,3],stride=[1,1,1,1],padding=[1,1,1,1],scale_factor=[1,1,2,2])
        self.conv7_2=convwithactivation4DRSTAR(2*cnum,1*cnum,kernel_size=[3,3,3,3],padding=[1,1,1,1],stride=[1,1,1,1])
        self.conv7_3=convwithactivation4DRSTAR(1*cnum,1*cnum,kernel_size=[3,3,3,3],padding=[1,1,1,1],stride=[1,1,1,1])

        ##output
        self.conv8=upconvwithactivation(1*cnum,1,kernel_size=[3,3,3,3],stride=[1,1,1,1],padding=[1,1,1,1],scale_factor=[1,2,1,1],ifrelu=0)

    def train(self, mode=True):
        super().train(mode)
        if mode and self.pida_da is not None and self.pida_da.fusion == 'residual':
            for child in self.children():
                if child is not self.pida_da:
                    child.eval()
        return self

    def _encode_to_conv3(self, x):
        x = self.conv1(x)
        x = self.conv1_3(self.conv1_2(x)) + x
        x1 = self.conv2(x)
        x1 = self.conv2_3(self.conv2_2(x1)) + x1
        return x, x1, self.conv3(x1)

    def _refine_conv3(self, features):
        return self.conv3_3(self.conv3_2(features)) + features

    def _prior_features(self, x):
        prior = torch.cat((torch.zeros_like(x[:, :1]), x[:, 1:2]), dim=1)
        _, _, key = self._encode_to_conv3(prior)
        return key, self._refine_conv3(key)

    def forward(self,x,return_aux=False):
        source = x
        x, x1, query = self._encode_to_conv3(x)
        x2 = self._refine_conv3(query)
        x3=self.conv4(x2)
        x3=self.conv4_3(self.conv4_2(x3))+x3

        if self.stam is not None:
            x3 = self.stam(x3)
        x3=self.conv5(x3)
        pyramid = self.pida_da is not None and getattr(self.pida_da,'version',1)==2
        pyramid_fa = self.pida_da is not None and getattr(self.pida_da,'version',1) in (3,4,5,6,7)
        if self.pida_da is None:
            skip = (x3, x2)
        elif pyramid:
            skip = (x3, x2, self.pida_da.forward_scale(source,x3,4))
        elif pyramid_fa:
            x3, _ = self.pida_da.forward_scale(source,x3,4)
            skip = (x3,x2)
        else:
            key, value = self._prior_features(source)
            aligned = self.pida_da.forward_volume(query, key, value, x3)
            skip = (x3, x2 + aligned) if self.pida_da.fusion == 'residual' else (x3, x2, aligned)
        x3=self.conv5_3(self.conv5_2(torch.cat(skip,dim=1)))+x3
        x3=self.conv6(x3)
        if pyramid_fa: x3, _ = self.pida_da.forward_scale(source,x3,2)
        skip = (x3,x1,self.pida_da.forward_scale(source,x3,2)) if pyramid else (x3,x1)
        x3=self.conv6_3(self.conv6_2(torch.cat(skip,dim=1)))+x3
        x3=self.conv7(x3)
        if pyramid_fa: x3, fine_aligned = self.pida_da.forward_scale(source,x3,1)
        skip = (x3,x,self.pida_da.forward_scale(source,x3,1)) if pyramid else (x3,x)
        x3=self.conv7_3(self.conv7_2(torch.cat(skip,dim=1)))+x3
        x3=self.conv8(x3)
        if return_aux:
            if self.pida_da is None or getattr(self.pida_da,'version',1) not in (4,5,6,7): raise ValueError('Prior auxiliary outputs require PIDA v4/v5/v6/v7')
            return self.pida_da.refine_output(source,x3,fine_aligned,return_aux=True)
        if pyramid_fa: x3=self.pida_da.refine_output(source,x3,fine_aligned)

        return x3
