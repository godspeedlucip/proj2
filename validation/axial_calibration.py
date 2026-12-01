"""Train a prior-guided full-scan axial additive calibration from observable profiles.

The corrected volume is p(t,z,y,x) + correction(z)*normalization_scale.
Per-slice GT error moments provide an exact training/evaluation objective for
this operation. They never enter the feature or inference graph. Model choice
uses biological-subject grouped CV on the original training scans only.
"""
import argparse
from dataclasses import dataclass
import math
from pathlib import Path
from statistics import fmean
import time
import numpy as np
import torch
from torch import nn
from rstar4d.training.checkpoint import atomic_save
from rstar4d.utils.io import atomic_json,read_json,read_jsonl,sha256


@dataclass
class Profile:
    case_id:str
    group:str
    features:np.ndarray
    counts:np.ndarray
    bias:np.ndarray
    sse:np.ndarray

    def __post_init__(self):
        self.features=np.asarray(self.features,dtype=np.float64);self.counts=np.asarray(self.counts,dtype=np.float64)
        self.bias=np.asarray(self.bias,dtype=np.float64);self.sse=np.asarray(self.sse,dtype=np.float64)
        z=len(self.features)
        if self.features.ndim!=2 or any(a.shape!=(z,) for a in (self.counts,self.bias,self.sse)) or not all(np.isfinite(a).all() for a in (self.features,self.counts,self.bias,self.sse)):
            raise ValueError('Malformed axial profile')
        if self.counts.sum()<=0 or (self.counts<0).any() or (self.sse<0).any() or (self.sse+1e-8*np.maximum(1,self.sse)<self.counts*self.bias**2).any():
            raise ValueError('Invalid error moments')

    @property
    def irreducible(self):return np.maximum(self.sse-self.counts*self.bias**2,0.)


def corrected_mse(p,delta):
    d=np.asarray(delta,dtype=np.float64)
    if d.shape!=p.bias.shape or not np.isfinite(d).all():raise ValueError('Invalid correction shape')
    return max(float((p.irreducible+p.counts*(p.bias+d)**2).sum()/p.counts.sum()),1e-20)


def corrected_psnr(p,delta,peak=2.5):return 10*math.log10(peak**2/corrected_mse(p,delta))


def group_folds(profiles,n):
    groups={p.group for p in profiles}
    if not 2<=n<=len(groups):raise ValueError('Insufficient biological groups for CV')
    assignment=[[] for _ in range(n)];sizes=[0]*n
    by={g:[p for p in profiles if p.group==g] for g in groups}
    for group in sorted(groups,key=lambda g:(-len(by[g]),g)):
        slot=min(range(n),key=lambda k:(sizes[k],k));assignment[slot].append(group);sizes[slot]+=len(by[group])
    return [([p for p in profiles if p.group not in held],[p for p in profiles if p.group in held]) for held in assignment]


def fit_scaler(arrays):
    mean=np.mean([a.mean(0) for a in arrays],axis=0);square=np.mean([(a*a).mean(0) for a in arrays],axis=0)
    std=np.sqrt(np.maximum(square-mean*mean,1e-8));return mean,std


def _scale(x,mean,std):return np.clip((np.asarray(x,dtype=np.float64)-mean)/std,-12.,12.)


def _smooth(x,window):
    radius=window//2;p=np.pad(x,((radius,radius),(0,0)),mode='edge');c=np.concatenate((np.zeros((1,x.shape[1])),np.cumsum(p,axis=0)),0)
    return (c[window:]-c[:-window])/window


def ridge_design(x):
    """Local/global observable context, no label-dependent image operations."""
    z=len(x);rel=(np.arange(z)+.5)/z;core=x[int(.2*z):max(int(.2*z)+1,int(.8*z))];global_mean=x.mean(0);global_std=x.std(0)
    constant=np.broadcast_to(np.concatenate((global_mean,global_std,core.mean(0))),(z,3*x.shape[1]))
    position=np.stack((rel,rel**2,rel**3,np.minimum(rel,1-rel),np.sin(2*np.pi*rel),np.cos(2*np.pi*rel)),1)
    # Global anatomy and input calibration interact with axial location.
    return np.concatenate((x,_smooth(x,9),_smooth(x,33),_smooth(x,129),constant,position,rel[:,None]*global_mean[None]),1)


def fit_ridge(profiles,alpha=.1,iterations=4):
    if alpha<=0 or iterations<1:raise ValueError('Invalid ridge setup')
    mean,std=fit_scaler([p.features for p in profiles]);design=[ridge_design(_scale(p.features,mean,std)) for p in profiles]
    dm,ds=fit_scaler(design);design=[np.column_stack((np.ones(len(a)),_scale(a,dm,ds))) for a in design]
    d=design[0].shape[1];penalty=np.eye(d)*alpha;penalty[0,0]=0.;weights=np.ones(len(profiles));coef=np.zeros(d)
    # Reweight by each scan's current MSE to approximate scan-equal log-MSE.
    for _ in range(iterations):
        A=np.zeros((d,d));b=np.zeros(d)
        for w,p,D in zip(weights,profiles,design):
            wv=w*p.counts/p.counts.sum();A+=D.T@(D*wv[:,None]);b+=D.T@(wv*(-p.bias))
        coef=np.linalg.solve(A/len(profiles)+penalty,b/len(profiles));mse=np.asarray([corrected_mse(p,np.clip(D@coef,-1.5,1.5)) for p,D in zip(profiles,design)])
        weights=1/np.maximum(mse,1e-5);weights=np.clip(weights/weights.mean(),.1,10.);weights/=weights.mean()
    return {'method':'ridge','alpha':alpha,'iterations':iterations,'raw_mean':mean.tolist(),'raw_std':std.tolist(),'design_mean':dm.tolist(),'design_std':ds.tolist(),'coef':coef.tolist(),'max_abs_delta':1.5}


class AxialBlock(nn.Module):
    def __init__(self,width,dilation):
        super().__init__();self.conv1=nn.Conv1d(width,width,5,padding=2*dilation,dilation=dilation,padding_mode='replicate');self.conv2=nn.Conv1d(width,width,3,padding=dilation,dilation=dilation,padding_mode='replicate');self.act=nn.LeakyReLU(.1)
        for layer in (self.conv1,self.conv2):nn.init.kaiming_normal_(layer.weight,a=.1);nn.init.zeros_(layer.bias)
    def forward(self,x):return self.act(x+.5*self.conv2(self.act(self.conv1(x))))


class AxialPriorCalibration(nn.Module):
    """Independent source FE, multi-scale axial aggregation, whole-scan context."""
    def __init__(self,names,width=24):
        super().__init__();self.names=list(names);self.width=width;self.groups=[]
        used=set()
        for prefix in ('host_','fdk_','prior_'):
            ids=[i for i,name in enumerate(names) if name.startswith(prefix) and 'minus' not in name and 'correlation' not in name]
            if not ids:raise ValueError(f'Missing {prefix} observable features')
            self.groups.append(ids);used.update(ids)
        context=[i for i in range(len(names)) if i not in used];self.groups.append(context or list(range(len(names))))
        self.encoders=nn.ModuleList(nn.Sequential(nn.Conv1d(len(ids),8,5,padding=2,padding_mode='replicate'),nn.LeakyReLU(.1),nn.Conv1d(8,8,3,padding=1,padding_mode='replicate'),nn.LeakyReLU(.1)) for ids in self.groups)
        self.global_context=nn.Sequential(nn.Linear(3*len(names),width),nn.LeakyReLU(.1),nn.Linear(width,width),nn.LeakyReLU(.1))
        self.fusion=nn.Sequential(nn.Conv1d(32+width,width,1),nn.LeakyReLU(.1));self.blocks=nn.Sequential(*(AxialBlock(width,d) for d in (1,2,4,8,16)))
        self.head=nn.Conv1d(width,1,1);nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)

    def forward(self,x):
        if x.ndim!=3 or x.shape[1]!=len(self.names):raise ValueError('Expected B,F,Z axial profile')
        z=x.shape[-1];core=x[...,int(.2*z):max(int(.2*z)+1,int(.8*z))]
        global_context=self.global_context(torch.cat((x.mean(-1),x.std(-1,unbiased=False),core.mean(-1)),1)).unsqueeze(-1).expand(-1,-1,z)
        features=[enc(x[:,ids]) for enc,ids in zip(self.encoders,self.groups)];h=self.fusion(torch.cat((*features,global_context),1))
        return 1.5*self.head(self.blocks(h))[:,0].tanh()


def fit_neural(profiles,names,epochs=80,lr=.001,width=24,seed=2026):
    torch.manual_seed(seed);mean,std=fit_scaler([p.features for p in profiles]);net=AxialPriorCalibration(names,width);opt=torch.optim.Adam(net.parameters(),lr=lr,weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.PolynomialLR(opt,total_iters=epochs,power=.9);tensors=[]
    for p in profiles:
        x=torch.from_numpy(_scale(p.features,mean,std).T.copy()).float().unsqueeze(0)
        n=torch.from_numpy(p.counts).float();bias=torch.from_numpy(p.bias).float();irreducible=torch.from_numpy(p.irreducible).float();tensors.append((x,n,bias,irreducible))
    for epoch in range(epochs):
        net.train();order=np.random.default_rng([seed,epoch]).permutation(len(tensors))
        for start in range(0,len(order),4):
            opt.zero_grad(set_to_none=True);chunk=order[start:start+4];losses=[]
            for j in chunk:
                x,n,b,irr=tensors[int(j)];delta=net(x)[0];mse=(irr.sum()+(n*(delta+b).square()).sum())/n.sum()
                smooth=(delta[1:]-delta[:-1]).square().mean() if len(delta)>1 else delta.new_zeros(())
                losses.append(mse.clamp_min(1e-8).log()+.03*smooth+.005*delta.square().mean())
            torch.stack(losses).mean().backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
        scheduler.step()
    return {'method':'neural','feature_names':list(names),'width':width,'epochs':epochs,'lr':lr,'raw_mean':mean.tolist(),'raw_std':std.tolist(),
            'state_dict':{k:v.detach().cpu() for k,v in net.state_dict().items()},'max_abs_delta':1.5}


def predict_calibration(model,features):
    x=np.asarray(features,dtype=np.float64);kind=model['method']
    if kind=='identity':return np.zeros(len(x),dtype=np.float64)
    x=_scale(x,np.asarray(model['raw_mean']),np.asarray(model['raw_std']))
    if kind=='ridge':
        d=ridge_design(x);d=np.column_stack((np.ones(len(d)),_scale(d,np.asarray(model['design_mean']),np.asarray(model['design_std']))))
        return np.clip(d@np.asarray(model['coef']),-model['max_abs_delta'],model['max_abs_delta'])
    if kind=='neural':
        net=AxialPriorCalibration(model['feature_names'],model['width']);net.load_state_dict(model['state_dict']);net.eval()
        with torch.no_grad():return net(torch.from_numpy(x.T.copy()).float().unsqueeze(0))[0].numpy().astype(np.float64)
    raise ValueError('Unknown calibration model')


def load_profiles(root,manifest,split_path,partial=False):
    rows={r['case_id']:r for r in read_jsonl(manifest)};split=read_json(split_path);expected={name:{r['case_id'] for r in rows.values() if str(r['animal_id']) in split[name]} for name in ('train','val')}
    found={'train':{},'val':{}};names=None;host_hash=None;manifest_hash=sha256(manifest)
    for directory in sorted(root.iterdir()):
        if not directory.is_dir() or not (directory/'protocol.json').is_file():continue
        protocol=read_json(directory/'protocol.json');kind=protocol['split']
        if kind not in found or protocol['manifest_sha256']!=manifest_hash:raise ValueError('Unexpected profile split or data')
        if protocol['tile_zyx']!=[16,128,128] or protocol['overlap_zyx']!=[8,64,64] or protocol['normalization']!={'scale':.02,'offset':0.} or protocol['feature_stride_xy']!=4:
            raise ValueError('Profile protocol mismatch')
        if host_hash is None:host_hash=protocol['checkpoint_sha256']
        if host_hash!=protocol['checkpoint_sha256'] or not set(protocol['case_ids'])<=expected[kind]:raise ValueError('Host or split mismatch')
        for file in sorted((directory/'cases').glob('*.json')):
            a=read_json(file);cid=a['case_id']
            if cid not in protocol['case_ids'] or cid in found[kind] or a['split']!=kind or a['source_sha256']!=rows[cid]['sha256'] or a['checkpoint_sha256']!=host_hash:
                raise ValueError('Duplicate or incompatible profile')
            if names is None:names=a['feature_names']
            if a['feature_names']!=names:raise ValueError('Inconsistent observable feature schema')
            p=Profile(cid,rows[cid].get('biological_animal_id') or rows[cid]['animal_id'],a['features'],a['valid_counts'],a['host_bias_normalized'],a['host_sse_normalized'])
            if p.features.shape[1]!=len(names) or abs(corrected_psnr(p,np.zeros_like(p.bias))-a['host_psnr_db'])>1e-6:raise ValueError('Profile metric mismatch')
            found[kind][cid]=p
    if set(found['val'])!=expected['val']:raise ValueError('Require all original six validation profiles')
    if not partial and set(found['train'])!=expected['train']:raise ValueError('Require all original 44 train profiles')
    train=list(found['train'].values());val=list(found['val'].values())
    if len(train)<8 or len({p.group for p in train})<3:raise ValueError('Insufficient train profiles/biological groups even for provisional CV')
    return train,val,names,host_hash,{'train_complete':set(found['train'])==expected['train'],'train_count':len(train),'val_count':len(val)}


def evaluate(model,profiles):
    rows=[]
    for p in profiles:
        delta=predict_calibration(model,p.features);base=corrected_psnr(p,np.zeros_like(delta));actual=corrected_psnr(p,delta);oracle=corrected_psnr(p,-p.bias)
        rows.append({'case_id':p.case_id,'biological_group':p.group,'host_psnr_db':base,'corrected_psnr_db':actual,'delta_psnr_db':actual-base,
                     'slice_bias_oracle_psnr_db':oracle,'correction_rms_normalized':float(np.sqrt((delta**2).mean())),
                     'corrected_mse_normalized':corrected_mse(p,delta)})
    return {'scan_equal_mean':{k:fmean(r[k] for r in rows) for k in ('host_psnr_db','corrected_psnr_db','delta_psnr_db','slice_bias_oracle_psnr_db')},'scans':rows}


def run(root,out,manifest,split_path,partial,models,neural_epochs):
    torch.set_num_threads(2);train,val,names,host_hash,counts=load_profiles(root,manifest,split_path,partial)
    folds=group_folds(train,min(5,len({p.group for p in train})));candidates=[('identity',None)]+[(f'ridge_{a:g}',a) for a in (.001,.01,.1,1.,10.)]
    if models=='both':candidates.append(('neural',None))
    out.mkdir(parents=True,exist_ok=True)
    if (out/'calibration.pt').exists():raise FileExistsError('Use new calibration result directory')
    protocol={'scope':'train-biological-group-CV model selection; six full validation scans only; no test','host_sha256':host_hash,
              'manifest_sha256':sha256(manifest),'split_sha256':sha256(split_path),'feature_names':names,**counts,
              'train_case_ids':[p.case_id for p in train],'val_case_ids':[p.case_id for p in val],
              'folds':[{'train':[p.case_id for p in a],'held_out':[p.case_id for p in b],'held_out_groups':sorted({p.group for p in b})} for a,b in folds]}
    atomic_json(out/'protocol.json',protocol)
    def fit(label,arg,profiles):
        if label=='identity':return {'method':'identity'}
        if label=='neural':return fit_neural(profiles,names,epochs=neural_epochs)
        return fit_ridge(profiles,arg)
    cv={}
    for label,arg in candidates:
        start=time.perf_counter();rows=[]
        for a,b in folds:rows.extend(evaluate(fit(label,arg,a),b)['scans'])
        cv[label]={'scan_equal_delta_psnr_db':fmean(r['delta_psnr_db'] for r in rows),'scan_equal_corrected_psnr_db':fmean(r['corrected_psnr_db'] for r in rows),'scans':rows,'seconds':time.perf_counter()-start}
        atomic_json(out/'cross_validation.json',cv);print(label,cv[label]['scan_equal_delta_psnr_db'],flush=True)
    winner=max(candidates,key=lambda c:cv[c[0]]['scan_equal_delta_psnr_db']);model=fit(*winner,train)
    result=evaluate(model,val);summary={'scope':'actual additive correction predicted solely from observable host/raw profiles; exact full-val moments; no test',
        'selected_by_train_group_cv':winner[0],'train_cv_delta_psnr_db':cv[winner[0]]['scan_equal_delta_psnr_db'],**counts,'validation':result}
    atomic_save(out/'calibration.pt',{'kind':'axial_prior_calibration','host_sha256':host_hash,'feature_names':names,'normalization_scale':.02,
                'model':model,'protocol':protocol,'summary':summary});atomic_json(out/'validation_results.json',summary);print(summary,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--profiles',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--manifest',type=Path,default=Path('/data2/liuyang/proj_2/rstar-stam-pida/data/manifest.jsonl'));p.add_argument('--split',type=Path,default=Path('/data2/liuyang/proj_2/rstar-stam-pida/data/scan_split.json'))
    p.add_argument('--partial-train',action='store_true');p.add_argument('--models',choices=['ridge','both'],default='both');p.add_argument('--neural-epochs',type=int,default=80);a=p.parse_args()
    run(a.profiles,a.out,a.manifest,a.split,a.partial_train,a.models,a.neural_epochs)
