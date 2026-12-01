"""Full-scan, prior-guided common spatial residual calibration.

The input is the observable coarse feature grid computed from RSTAR+STAM,
FDK and static prior. The target is a phase-shared additive correction field;
GT-valid block error moments are training labels, never input features.
Train biological-group CV selects model/regularization; full validation
is scored exactly for piecewise-constant correction, without test access.
"""
import argparse
from dataclasses import dataclass
import math
from pathlib import Path
from statistics import fmean
import time
import numpy as np
from scipy.ndimage import uniform_filter
import torch
from torch import nn
from rstar4d.training.checkpoint import atomic_save
from rstar4d.utils.io import atomic_json,read_json,read_jsonl,sha256
from validation.axial_calibration import fit_scaler,group_folds


@dataclass
class CoarseProfile:
    case_id: str
    group: str
    features: np.ndarray
    counts: np.ndarray
    bias: np.ndarray
    sse: np.ndarray

    def __post_init__(self):
        self.features=np.asarray(self.features,dtype=np.float32)
        self.counts=np.asarray(self.counts,dtype=np.float64);self.bias=np.asarray(self.bias,dtype=np.float64);self.sse=np.asarray(self.sse,dtype=np.float64)
        if self.features.ndim!=4 or any(a.shape!=self.features.shape[:3] for a in (self.counts,self.bias,self.sse)) or not all(np.isfinite(a).all() for a in (self.features,self.counts,self.bias,self.sse)):
            raise ValueError('Malformed coarse feature grid or error moments')
        if self.counts.sum()<=0 or (self.counts<0).any() or (self.sse<0).any() or (self.sse+1e-8*np.maximum(1,self.sse)<self.counts*self.bias**2).any():
            raise ValueError('Invalid coarse error moments')

    @property
    def irreducible(self):return np.maximum(self.sse-self.counts*self.bias**2,0.)


def coarse_mse(p,delta):
    d=np.asarray(delta,dtype=np.float64)
    if d.shape!=p.bias.shape or not np.isfinite(d).all():raise ValueError('Invalid correction grid')
    return max(float((p.irreducible+p.counts*(p.bias+d)**2).sum()/p.counts.sum()),1e-20)


def coarse_psnr(p,delta,peak=2.5):return 10*math.log10(peak**2/coarse_mse(p,delta))


def expand_block_delta(delta,block,shape):
    d=np.asarray(delta);block=tuple(map(int,block));shape=tuple(map(int,shape))
    if d.ndim!=3 or len(block)!=3 or len(shape)!=3 or min(block)<1 or min(shape)<1 or d.shape!=tuple((n+k-1)//k for n,k in zip(shape,block)):
        raise ValueError('Incompatible full-volume/block correction geometry')
    for i,k in enumerate(block):d=np.repeat(d,k,axis=i)
    return d[:shape[0],:shape[1],:shape[2]]


def _flat(x):return x.reshape(-1,x.shape[-1])


def _scale(x,mean,std):return np.clip((np.asarray(x,dtype=np.float32)-np.asarray(mean,dtype=np.float32))/np.asarray(std,dtype=np.float32),-12,12)


def coarse_design(x):
    """Local multi-reference context, axial/global summaries and geometry."""
    if x.ndim!=4:raise ValueError('Expected Z,Y,X,F')
    z,y,w,f=x.shape;flat=_flat(x);mean=flat.mean(0);std=flat.std(0)
    local=uniform_filter(x,size=(3,3,3,1),mode='nearest');wide=uniform_filter(x,size=(13,5,5,1),mode='nearest')
    axial=x.mean((1,2),keepdims=True);axial=np.broadcast_to(axial,x.shape)
    global_fields=np.broadcast_to(np.concatenate((mean,std)),(*x.shape[:3],2*f))
    coords=np.meshgrid(*[(np.arange(n,dtype=np.float32)+.5)/n for n in (z,y,w)],indexing='ij')
    position=np.stack([*coords,*(q*q for q in coords),*(np.minimum(q,1-q) for q in coords)],-1)
    return np.concatenate((x,local,wide,axial,global_fields,position),axis=-1)


class CoarseRidgeFitter:
    """Cache train-only per-scan weighted normal equations for efficient CV."""
    def __init__(self,profiles):
        self.profiles=profiles;self.mean,self.std=fit_scaler([_flat(p.features).astype(np.float64) for p in profiles])
        designs=[_flat(coarse_design(_scale(p.features,self.mean,self.std))) for p in profiles]
        self.dm,self.ds=fit_scaler([a.astype(np.float64) for a in designs]);self.stats=[];self.designs=[]
        for p,a in zip(profiles,designs):
            D=np.column_stack((np.ones(len(a),dtype=np.float32),_scale(a,self.dm,self.ds)))
            # Separate per-scan moments avoid large concatenated train matrices.
            w=(p.counts.ravel()/p.counts.sum()).astype(np.float32);b=-p.bias.ravel().astype(np.float32)
            A=D.T@(D*w[:,None]);B=D.T@(b*w);self.stats.append((A.astype(np.float64),B.astype(np.float64)));self.designs.append(D)
        self.dim=self.designs[0].shape[1]

    def fit(self,alpha=.1,iterations=4):
        if alpha<=0 or iterations<1:raise ValueError('Invalid ridge setup')
        N=len(self.profiles);penalty=np.eye(self.dim)*alpha;penalty[0,0]=0.;weights=np.ones(N);coef=np.zeros(self.dim)
        for _ in range(iterations):
            A=sum(w*a for w,(a,_) in zip(weights,self.stats));B=sum(w*b for w,(_,b) in zip(weights,self.stats))
            coef=np.linalg.solve(A/N+penalty,B/N)
            mse=np.asarray([coarse_mse(p,np.clip(D@coef,-1.5,1.5).reshape(p.bias.shape)) for p,D in zip(self.profiles,self.designs)])
            weights=1/np.maximum(mse,1e-6);weights=np.clip(weights/weights.mean(),.1,10.);weights/=weights.mean()
        return {'method':'ridge','alpha':alpha,'iterations':iterations,'raw_mean':self.mean.tolist(),'raw_std':self.std.tolist(),
                'design_mean':self.dm.tolist(),'design_std':self.ds.tolist(),'coef':coef.tolist(),'max_abs_delta':1.5}


def fit_coarse_ridge(profiles,alpha=.1,iterations=4):return CoarseRidgeFitter(profiles).fit(alpha,iterations)


def fit_coarse_transfer(profiles,names,step_count=20):
    """Bounded convex low-frequency transfer from static and phase-mean priors.

    Coefficients are fit only on training scans by scan-equal log-MSE. The
    original host retains at least zero weight; there is no extrapolation.
    Quadratic error moments make the grid search exact and inexpensive.
    """
    if step_count<1 or not profiles:raise ValueError('Invalid transfer fit')
    ids=[names.index(k) for k in ('host_minus_prior','host_minus_fdk')];moments=[]
    for p in profiles:
        X=p.features[...,ids].reshape(-1,2).astype(np.float64);w=p.counts.ravel()/p.counts.sum();b=p.bias.ravel()
        moments.append((p.sse.sum()/p.counts.sum(),X.T@(w*b),X.T@(X*w[:,None])))
    base=np.array([v[0] for v in moments]);linear=np.stack([v[1] for v in moments]);quadratic=np.stack([v[2] for v in moments]);best=(float('inf'),0.,0.)
    for i in range(step_count+1):
        for j in range(step_count+1-i):
            a=np.array([i/step_count,j/step_count]);mse=base-2*linear@a+np.einsum('i,nij,j->n',a,quadratic,a);score=float(np.log(np.maximum(mse,1e-20)).mean())
            if (score,i+j,i)<(best[0],round((best[1]+best[2])*step_count),round(best[1]*step_count)):best=(score,float(a[0]),float(a[1]))
    return {'method':'prior_transfer','feature_indices':ids,'static_alpha':best[1],'temporal_alpha':best[2],'step_count':step_count}


class CoarseTransferGate(nn.Module):
    """Confidence-conditioned convex aggregation of host and two priors."""
    def __init__(self,features,initial=(.2,.2),width=16):
        super().__init__();self.body=nn.Sequential(nn.Conv3d(features,width,1),nn.LeakyReLU(.1),nn.Conv3d(width,width,1),nn.LeakyReLU(.1));self.head=nn.Conv3d(width,3,1)
        a,b=initial;w=torch.tensor([max(1-a-b,.025),max(a,.025),max(b,.025)]);w=w/w.sum()
        nn.init.zeros_(self.head.weight);self.head.bias.data.copy_(w.log())

    def forward(self,features,raw_differences):
        if features.ndim!=5 or raw_differences.ndim!=5 or raw_differences.shape[1]!=2 or features.shape[0]!=raw_differences.shape[0] or features.shape[2:]!=raw_differences.shape[2:]:raise ValueError('Incompatible gate inputs')
        gates=self.head(self.body(features)).softmax(1);delta=-(gates[:,1:]*raw_differences).sum(1)
        return delta,gates


def _gate_features(names):return [i for i,n in enumerate(names) if n not in ('phase_count','axial_length','height','width')]


def _gate_tensors(x,ids,mean,std,diff_ids):
    return (_tensor_grid(x[...,ids],mean,std),torch.from_numpy(np.ascontiguousarray(np.moveaxis(x[...,diff_ids],-1,0))).float().unsqueeze(0))


def fit_gated_transfer(profiles,names,epochs=60,lr=.005,width=16,seed=2026,device='cpu'):
    if epochs<1:raise ValueError('Invalid gate schedule')
    device=torch.device(device);torch.manual_seed(seed);constant=fit_coarse_transfer(profiles,names);diff_ids=constant['feature_indices'];ids=_gate_features(names)
    mean,std=fit_scaler([_flat(p.features[...,ids]).astype(np.float64) for p in profiles]);net=CoarseTransferGate(len(ids),(constant['static_alpha'],constant['temporal_alpha']),width).to(device)
    opt=torch.optim.Adam(net.parameters(),lr=lr,weight_decay=1e-4);sched=torch.optim.lr_scheduler.PolynomialLR(opt,total_iters=epochs,power=.9)
    data=[(*_gate_tensors(p.features,ids,mean,std,diff_ids),torch.from_numpy(p.counts).float(),torch.from_numpy(p.bias).float(),torch.from_numpy(p.irreducible).float()) for p in profiles]
    for epoch in range(epochs):
        net.train();order=np.random.default_rng([seed,epoch]).permutation(len(data))
        for start in range(0,len(order),4):
            chunk=order[start:start+4];opt.zero_grad(set_to_none=True)
            for j in chunk:
                x,raw,n,b,irr=(v.to(device) for v in data[int(j)]);delta,g=net(x,raw);d=delta[0];mse=(irr.sum()+(n*(b+d).square()).sum())/n.sum()
                smooth=sum(torch.diff(g,dim=k).square().mean() for k in (2,3,4) if g.shape[k]>1)
                loss=mse.clamp_min(1e-8).log()+.001*smooth+.001*d.square().mean();(loss/len(chunk)).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
        sched.step()
    return {'method':'gated_transfer','feature_names':list(names),'gate_ids':ids,'diff_ids':diff_ids,'raw_mean':mean.tolist(),'raw_std':std.tolist(),'width':width,'epochs':epochs,'lr':lr,
            'initial_transfer':constant,'state_dict':{k:v.detach().cpu() for k,v in net.state_dict().items()}}


class SpatialBlock(nn.Module):
    def __init__(self,width,dilation):
        super().__init__();self.depthwise=nn.Conv3d(width,width,3,dilation=dilation,padding=dilation,groups=width,padding_mode='replicate');self.mix=nn.Conv3d(width,width,1);self.act=nn.LeakyReLU(.1)
    def forward(self,x):return self.act(x+.5*self.mix(self.act(self.depthwise(x))))


class CoarsePriorCalibration(nn.Module):
    """Separate host/FDK/prior FE, full-scan context, multi-scale spatial FA.

    This is a global 4D adaptation, not a reproduction of the paper DA.
    The bounded, zero-initialized head gives exact host identity initially.
    """
    def __init__(self,names,width=24):
        super().__init__();self.names=list(names);self.width=width;self.groups=[];used=set()
        for prefix in ('host_','fdk_','prior_'):
            ids=[i for i,s in enumerate(names) if s.startswith(prefix) and 'minus' not in s and 'corr' not in s]
            if not ids:raise ValueError(f'Missing {prefix} observable features')
            self.groups.append(ids);used.update(ids)
        self.groups.append([i for i in range(len(names)) if i not in used] or list(range(len(names))))
        self.encoders=nn.ModuleList(nn.Sequential(nn.Conv3d(len(ids),8,1),nn.LeakyReLU(.1),SpatialBlock(8,1)) for ids in self.groups)
        self.global_context=nn.Sequential(nn.Linear(2*len(names),width),nn.LeakyReLU(.1),nn.Linear(width,width),nn.LeakyReLU(.1))
        self.fusion=nn.Sequential(nn.Conv3d(32+width,width,1),nn.LeakyReLU(.1))
        self.blocks=nn.Sequential(*(SpatialBlock(width,d) for d in (1,2,4,8,1)))
        self.head=nn.Conv3d(width,1,1);nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)

    def forward(self,x):
        if x.ndim!=5 or x.shape[1]!=len(self.names):raise ValueError('Expected B,F,Z,Y,X coarse features')
        g=self.global_context(torch.cat((x.mean((2,3,4)),x.std((2,3,4),unbiased=False)),1))[:,:,None,None,None].expand(-1,-1,*x.shape[2:])
        h=self.fusion(torch.cat([*(enc(x[:,ids]) for enc,ids in zip(self.encoders,self.groups)),g],1))
        return 1.5*self.head(self.blocks(h))[:,0].tanh()


def _tensor_grid(x,mean,std):return torch.from_numpy(np.ascontiguousarray(np.moveaxis(_scale(x,mean,std),-1,0))).unsqueeze(0)


def fit_coarse_neural(profiles,names,epochs=40,lr=.001,width=24,seed=2026,device='cpu'):
    if epochs<1:raise ValueError('Invalid epoch horizon')
    torch.manual_seed(seed);device=torch.device(device);mean,std=fit_scaler([_flat(p.features).astype(np.float64) for p in profiles]);net=CoarsePriorCalibration(names,width).to(device)
    opt=torch.optim.Adam(net.parameters(),lr=lr,weight_decay=1e-4);sched=torch.optim.lr_scheduler.PolynomialLR(opt,total_iters=epochs,power=.9)
    data=[(_tensor_grid(p.features,mean,std),torch.from_numpy(p.counts).float(),torch.from_numpy(p.bias).float(),torch.from_numpy(p.irreducible).float()) for p in profiles]
    for epoch in range(epochs):
        net.train();order=np.random.default_rng([seed,epoch]).permutation(len(data))
        for start in range(0,len(order),4):
            chunk=order[start:start+4];opt.zero_grad(set_to_none=True)
            for i in chunk:
                x,n,b,irr=(v.to(device) for v in data[int(i)]);delta=net(x)[0]
                mse=(irr.sum()+(n*(b+delta).square()).sum())/n.sum();smooth=sum(torch.diff(delta,dim=d).square().mean() for d in range(3) if delta.shape[d]>1)
                loss=mse.clamp_min(1e-8).log()+.03*smooth+.005*delta.square().mean();(loss/len(chunk)).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
        sched.step()
    return {'method':'neural','feature_names':list(names),'width':width,'epochs':epochs,'lr':lr,'raw_mean':mean.tolist(),'raw_std':std.tolist(),
            'state_dict':{k:v.detach().cpu() for k,v in net.state_dict().items()},'max_abs_delta':1.5}


def predict_coarse(model,features,device='cpu'):
    x=np.asarray(features,dtype=np.float32);kind=model['method']
    if kind=='identity':return np.zeros(x.shape[:3],dtype=np.float64)
    if kind=='prior_transfer':
        a=np.array([model['static_alpha'],model['temporal_alpha']],dtype=np.float64)
        return -(x[...,model['feature_indices']].astype(np.float64)@a)
    if kind=='gated_transfer':
        net=CoarseTransferGate(len(model['gate_ids']),width=model['width']);net.load_state_dict(model['state_dict']);net.to(device).eval()
        a,b=_gate_tensors(x,model['gate_ids'],model['raw_mean'],model['raw_std'],model['diff_ids'])
        with torch.no_grad():return net(a.to(device),b.to(device))[0][0].cpu().numpy().astype(np.float64)
    if kind=='ridge':
        D=_flat(coarse_design(_scale(x,model['raw_mean'],model['raw_std'])));D=np.column_stack((np.ones(len(D),dtype=np.float32),_scale(D,model['design_mean'],model['design_std'])))
        return np.clip(D@np.asarray(model['coef']),-model['max_abs_delta'],model['max_abs_delta']).reshape(x.shape[:3])
    if kind=='neural':
        net=CoarsePriorCalibration(model['feature_names'],model['width']);net.load_state_dict(model['state_dict']);net.to(device).eval()
        with torch.no_grad():return net(_tensor_grid(x,model['raw_mean'],model['raw_std']).to(device))[0].cpu().numpy().astype(np.float64)
    raise ValueError('Unknown calibration method')


def load_coarse_profiles(roots,manifest,split_path,require_train,require_validation=True):
    rows={r['case_id']:r for r in read_jsonl(manifest)};split=read_json(split_path);expected={name:{r['case_id'] for r in rows.values() if str(r['animal_id']) in split[name]} for name in ('train','val')}
    found={'train':{},'val':{}};names=block=host_hash=None;manifest_hash=sha256(manifest)
    for root in roots:
        for folder in sorted(root.iterdir()):
            if not folder.is_dir() or not (folder/'protocol.json').is_file():continue
            protocol=read_json(folder/'protocol.json');kind=protocol['split'];shape=protocol.get('coarse_block_zyx')
            if not shape or (kind=='val' and not require_validation):continue
            if kind not in found or protocol['manifest_sha256']!=manifest_hash or protocol['tile_zyx']!=[16,128,128] or protocol['overlap_zyx']!=[8,64,64] or protocol['normalization']!={'scale':.02,'offset':0.} or protocol['tile_batch_size']!=1 or not set(protocol['case_ids'])<=expected[kind]:
                raise ValueError('Coarse profile protocol mismatch')
            if host_hash is None:host_hash=protocol['checkpoint_sha256'];block=tuple(shape)
            if host_hash!=protocol['checkpoint_sha256'] or block!=tuple(shape):raise ValueError('Inconsistent host or coarse geometry')
            for file in sorted((folder/'cases').glob('*.json')):
                a=read_json(file);cid=a['case_id']
                if cid not in protocol['case_ids'] or cid in found[kind] or a['split']!=kind or a['source_sha256']!=rows[cid]['sha256'] or a['checkpoint_sha256']!=host_hash:
                    raise ValueError('Duplicate or incompatible coarse profile')
                path=folder/a['coarse_profile']
                if sha256(path)!=a['coarse_sha256']:raise ValueError('Coarse file hash mismatch')
                with np.load(path,allow_pickle=False) as f:
                    current_names=f['feature_names'].tolist();cur_block=tuple(f['block_zyx'].tolist());full_shape=tuple(f['shape_zyx'].tolist())
                    if names is None:names=current_names
                    p=CoarseProfile(cid,rows[cid].get('biological_animal_id') or rows[cid]['animal_id'],f['features'],f['valid_counts'],f['bias'],f['sse'])
                if current_names!=names or cur_block!=block or p.features.shape[-1]!=len(names) or p.bias.shape!=tuple((n+k-1)//k for n,k in zip(full_shape,block)):
                    raise ValueError('Inconsistent coarse feature schema')
                if abs(coarse_psnr(p,np.zeros_like(p.bias))-a['host_psnr_db'])>1e-5 or abs(coarse_psnr(p,-p.bias)-a['coarse_block_bias_oracle_psnr_db'])>1e-5:raise ValueError('Coarse profile PSNR mismatch')
                found[kind][cid]=p
    if require_validation and set(found['val'])!=expected['val']:raise ValueError('Require all original validation scans with coarse profiles')
    train=list(found['train'].values());val=list(found['val'].values())
    if len(train)<require_train or len({p.group for p in train})<3:raise ValueError('Insufficient training scans or biological groups')
    return train,val,names,block,host_hash


def evaluate(model,profiles,device='cpu'):
    rows=[]
    for p in profiles:
        delta=predict_coarse(model,p.features,device);base=coarse_psnr(p,np.zeros_like(delta));actual=coarse_psnr(p,delta);oracle=coarse_psnr(p,-p.bias)
        rows.append({'case_id':p.case_id,'biological_group':p.group,'host_psnr_db':base,'corrected_psnr_db':actual,'delta_psnr_db':actual-base,
                     'block_bias_oracle_psnr_db':oracle,'correction_rms_normalized':float(np.sqrt((delta**2).mean())), 'corrected_mse_normalized':coarse_mse(p,delta)})
    return {'scan_equal_mean':{k:fmean(r[k] for r in rows) for k in ('host_psnr_db','corrected_psnr_db','delta_psnr_db','block_bias_oracle_psnr_db')},'scans':rows}


def run(roots,out,manifest,split_path,require_train,models,neural_epochs,device,train_only=False):
    torch.set_num_threads(2);train,val,names,block,host=load_coarse_profiles(roots,manifest,split_path,require_train,not train_only)
    folds=group_folds(train,min(5,len({p.group for p in train})));alphas=(.001,.01,.1,1.,10.);out.mkdir(parents=True,exist_ok=True)
    if (out/'calibration.pt').exists():raise FileExistsError('Use a new calibration output directory')
    protocol={'scope':('train-only biological-group CV selection; no validation or test' if train_only else 'train biological-group CV selection; exact complete validation via piecewise constant spatial residual; no test'),
              'host_sha256':host,'manifest_sha256':sha256(manifest),'split_sha256':sha256(split_path),'feature_names':names,'block_zyx':list(block),'train_count':len(train),'val_count':len(val),
              'train_case_ids':[p.case_id for p in train],'val_case_ids':[p.case_id for p in val],
              'folds':[{'train':[p.case_id for p in a],'held_out':[p.case_id for p in b],'held_out_groups':sorted({p.group for p in b})} for a,b in folds]}
    atomic_json(out/'protocol.json',protocol);cv={'identity':[]}|{f'ridge_{a:g}':[] for a in alphas}
    if all(k in names for k in ('host_minus_prior','host_minus_fdk')):cv['prior_transfer']=[]
    if models in ('gated','both') and 'prior_transfer' in cv:cv['gated_transfer']=[]
    if models=='both':cv['neural']=[]
    start=time.perf_counter()
    for i,(a,b) in enumerate(folds):
        fitter=CoarseRidgeFitter(a);cv['identity'].extend(evaluate({'method':'identity'},b)['scans'])
        for alpha in alphas:cv[f'ridge_{alpha:g}'].extend(evaluate(fitter.fit(alpha),b)['scans'])
        del fitter
        if 'prior_transfer' in cv:cv['prior_transfer'].extend(evaluate(fit_coarse_transfer(a,names),b)['scans'])
        if 'gated_transfer' in cv:cv['gated_transfer'].extend(evaluate(fit_gated_transfer(a,names,epochs=neural_epochs,device=device),b,device)['scans'])
        if models=='both':cv['neural'].extend(evaluate(fit_coarse_neural(a,names,epochs=neural_epochs,device=device),b,device)['scans'])
        atomic_json(out/'cross_validation_progress.json',{'completed_folds':i+1,'total_folds':len(folds),'rows':cv,'seconds':time.perf_counter()-start});print('completed CV fold',i+1,flush=True)
    scores={name:fmean(r['delta_psnr_db'] for r in rr) for name,rr in cv.items()};winner=max(scores,key=scores.get);atomic_json(out/'cross_validation.json',{'scores':scores,'rows':cv});print('train CV',scores,flush=True)
    model={'method':'identity'} if winner=='identity' else fit_coarse_transfer(train,names) if winner=='prior_transfer' else fit_gated_transfer(train,names,epochs=neural_epochs,device=device) if winner=='gated_transfer' else fit_coarse_neural(train,names,epochs=neural_epochs,device=device) if winner=='neural' else fit_coarse_ridge(train,float(winner.split('_')[1]))
    summary={'selected_by_train_group_cv':winner,'train_cv_delta_psnr_db':scores[winner],'train_count':len(train),'val_count':len(val)}
    if not train_only:summary['validation']=evaluate(model,val,device)
    atomic_save(out/'calibration.pt',{'kind':'coarse_prior_calibration','host_sha256':host,'feature_names':names,'block_zyx':list(block),'normalization_scale':.02,
                'model':model,'protocol':protocol,'summary':summary});atomic_json(out/('selection.json' if train_only else 'validation_results.json'),summary);print(summary,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--profiles',type=Path,nargs='+',required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--manifest',type=Path,default=Path('/data2/liuyang/proj_2/rstar-stam-pida/data/manifest.jsonl'));p.add_argument('--split',type=Path,default=Path('/data2/liuyang/proj_2/rstar-stam-pida/data/scan_split.json'))
    p.add_argument('--require-train',type=int,default=8);p.add_argument('--models',choices=['ridge','gated','both'],default='ridge');p.add_argument('--neural-epochs',type=int,default=40);p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--train-only',action='store_true');a=p.parse_args()
    run(a.profiles,a.out,a.manifest,a.split,a.require_train,a.models,a.neural_epochs,a.device,a.train_only)
