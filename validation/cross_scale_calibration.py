"""Axial-conditioned spatial prior residual, trained from exact scan moments.

The coarse branch preserves separate host/FDK/prior feature encoders, while
an independent 1-D branch passes whole-slice quantiles and axial context to
each spatial block. A learned reliability gate reweights the separate
spatial streams before fusion. Neither branch has access to GT at inference.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from validation.axial_calibration import fit_scaler,AxialBlock
from validation.coarse_calibration import SpatialBlock,_flat,_tensor_grid,_scale


def _groups(names):
    groups=[];used=set()
    for prefix in ('host_','fdk_','prior_'):
        ids=[i for i,x in enumerate(names) if x.startswith(prefix) and 'minus' not in x and 'corr' not in x]
        if not ids:raise ValueError(f'Missing {prefix} features')
        groups.append(ids);used.update(ids)
    return groups+[[i for i in range(len(names)) if i not in used] or list(range(len(names)))]


class CrossScalePriorCalibration(nn.Module):
    def __init__(self,coarse_names,axial_names,width=24,pyramid=False):
        super().__init__();self.cn=list(coarse_names);self.an=list(axial_names);self.cg=_groups(self.cn);self.ag=_groups(self.an)
        self.coarse_encoders=nn.ModuleList(nn.Sequential(nn.Conv3d(len(ids),8,1),nn.LeakyReLU(.1),SpatialBlock(8,1)) for ids in self.cg)
        self.axial_encoders=nn.ModuleList(nn.Sequential(nn.Conv1d(len(ids),8,5,padding=2,padding_mode='replicate'),nn.LeakyReLU(.1)) for ids in self.ag)
        self.axial_context=nn.Sequential(nn.Conv1d(32,width,1),nn.LeakyReLU(.1),*(AxialBlock(width,d) for d in (1,2,4,8)))
        self.global_context=nn.Sequential(nn.Linear(2*(len(self.cn)+len(self.an)),width),nn.LeakyReLU(.1),nn.Linear(width,width),nn.LeakyReLU(.1))
        self.reliability=nn.Conv3d(32+width,4,1);nn.init.zeros_(self.reliability.weight);nn.init.zeros_(self.reliability.bias)
        self.fusion=nn.Sequential(nn.Conv3d(32+2*width,width,1),nn.LeakyReLU(.1));self.blocks=nn.Sequential(*(SpatialBlock(width,d) for d in (1,2,4,8,1)))
        self.pyramid=nn.ModuleList(nn.Sequential(SpatialBlock(width,1),SpatialBlock(width,2)) for _ in (2,4)) if pyramid else None
        self.pyramid_fuse=nn.Conv3d(3*width,width,1) if pyramid else None
        self.head=nn.Conv3d(width,1,1);nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)

    def forward(self,x,a):
        if x.ndim!=5 or a.ndim!=3 or x.shape[1]!=len(self.cn) or a.shape[1]!=len(self.an) or x.shape[0]!=a.shape[0] or x.shape[2]!=a.shape[2]:raise ValueError('Expected aligned coarse B,F,Z,Y,X and axial B,F,Z')
        h=[enc(x[:,ids]) for enc,ids in zip(self.coarse_encoders,self.cg)];ax=self.axial_context(torch.cat([enc(a[:,ids]) for enc,ids in zip(self.axial_encoders,self.ag)],1))[:,:,:,None,None].expand(-1,-1,*x.shape[2:])
        g=self.global_context(torch.cat((x.mean((2,3,4)),x.std((2,3,4),unbiased=False),a.mean(2),a.std(2,unbiased=False)),1))[:,:,None,None,None].expand(-1,-1,*x.shape[2:])
        gate=2*self.reliability(torch.cat([*h,ax],1)).sigmoid();f=self.fusion(torch.cat([*(h[i]*gate[:,i:i+1] for i in range(4)),ax,g],1))
        if self.pyramid is not None:
            size=f.shape[2:];levels=[F.interpolate(layer(F.adaptive_avg_pool3d(f,tuple(max(1,(n+scale-1)//scale) for n in size))),size=size,mode='trilinear',align_corners=False) for layer,scale in zip(self.pyramid,(2,4))]
            f=f+.5*self.pyramid_fuse(torch.cat([f,*levels],1))
        return 1.5*self.head(self.blocks(f))[:,0].tanh()


def _axis_tensor(a,mean,std):return torch.from_numpy(np.ascontiguousarray(_scale(a,mean,std).T)).unsqueeze(0)


def fit_cross_scale(profiles,axial,coarse_names,axial_names,epochs=160,lr=.001,width=24,seed=2026,device='cpu',pyramid=False):
    if epochs<1 or not profiles:raise ValueError('Invalid fit specification')
    torch.manual_seed(seed);device=torch.device(device);by={p.case_id:p for p in axial};mean,std=fit_scaler([_flat(p.features).astype(np.float64) for p in profiles]);am,ast=fit_scaler([by[p.case_id].features for p in profiles]);net=CrossScalePriorCalibration(coarse_names,axial_names,width,pyramid).to(device)
    opt=torch.optim.Adam(net.parameters(),lr=lr,weight_decay=1e-4);sched=torch.optim.lr_scheduler.PolynomialLR(opt,total_iters=epochs,power=.9)
    data=[(_tensor_grid(p.features,mean,std),_axis_tensor(by[p.case_id].features,am,ast),torch.from_numpy(p.counts).float(),torch.from_numpy(p.bias).float(),torch.from_numpy(p.irreducible).float()) for p in profiles]
    for epoch in range(epochs):
        net.train();order=np.random.default_rng([seed,epoch]).permutation(len(data))
        for start in range(0,len(order),4):
            chunk=order[start:start+4];opt.zero_grad(set_to_none=True)
            for i in chunk:
                x,a,n,b,irr=(v.to(device) for v in data[int(i)]);delta=net(x,a)[0];mse=(irr.sum()+(n*(b+delta).square()).sum())/n.sum();smooth=sum(torch.diff(delta,dim=d).square().mean() for d in range(3) if delta.shape[d]>1)
                loss=mse.clamp_min(1e-8).log()+.03*smooth+.005*delta.square().mean();(loss/len(chunk)).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
        sched.step()
    return {'method':'cross_scale_neural','feature_names':list(coarse_names),'axial_feature_names':list(axial_names),'width':width,'epochs':epochs,'lr':lr,'seed':seed,'pyramid':pyramid,'raw_mean':mean.tolist(),'raw_std':std.tolist(),'axial_mean':am.tolist(),'axial_std':ast.tolist(),'state_dict':{k:v.detach().cpu() for k,v in net.state_dict().items()},'max_abs_delta':1.5}


def predict_cross_scale(model,axial_features,coarse_features,device='cpu'):
    net=CrossScalePriorCalibration(model['feature_names'],model['axial_feature_names'],model['width'],model.get('pyramid',False));net.load_state_dict(model['state_dict']);net.to(device).eval()
    x=_tensor_grid(coarse_features,model['raw_mean'],model['raw_std']);a=_axis_tensor(axial_features,model['axial_mean'],model['axial_std'])
    with torch.no_grad():return net(x.to(device),a.to(device))[0].cpu().numpy().astype(np.float64)
