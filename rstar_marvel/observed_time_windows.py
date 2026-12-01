"""Original contiguous acquisition-time PAR observations, never source-phase PAR.

Window contributions are exactly the previous MARVEL short-scan time bins.
An ECG histogram is metadata describing their mixture, not a reconstruction of
any source phase. No target image or true phase contribution enters inference.
"""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import h5py
import torch
from torch import nn
from torch.nn import functional as F
from .case import ViewTable
from .windows import ShortScan,select_windows,WINDOW_COUNT
from .phase_data_v2 import CORE,SCALE,coordinates
from .observed_refiner import ResidualUNet,highpass
from .phase_refiner import SpatialBlock,ResidualBlock

WINDOW_SCHEMA='observed_contiguous_time_window_par_v1'
WINDOW_FIELDS={'origins','raw_full','short','full','histograms','counts'}

def stat(path):
    s=Path(path).stat();return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns]

def window_metadata(groups,indices,gate_indices,phases):
    """Validate a contiguous partition; gate counts never define group membership."""
    groups=tuple(tuple(map(int,g)) for g in groups);idx=tuple(map(int,indices));gate=np.asarray(gate_indices)
    if len(groups)!=WINDOW_COUNT or not all(groups) or not idx or idx!=tuple(range(idx[0],idx[-1]+1)) or tuple(v for g in groups for v in g)!=idx or idx[0]<0 or idx[-1]>=len(gate):raise ValueError('Not the original contiguous time window partition')
    if tuple(sorted(set(phases)))!=tuple(phases) or not np.isin(gate,phases).all():raise ValueError('Invalid observed ECG gate indices')
    counts=np.asarray([len(g) for g in groups],np.float32)
    hist=np.asarray([[float(np.count_nonzero(gate[list(g)]==p))/len(g) for p in phases] for g in groups],np.float32)
    if not np.allclose(hist.sum(1),1,atol=1e-6):raise ValueError('Invalid mixture histogram')
    return hist,counts

def observed_windows(meta,angles,gates):
    s=meta['original_reconstruction_config']['settings'];phases=tuple(meta['phase_labels']);n=len(angles)
    if n!=s['n_projections'] or len(gates)!=n:raise ValueError('Acquisition index mismatch')
    views=ViewTable(range(n),np.arange(n,dtype=float),angles,gates,time_source='simulated_uniform_view_clock_nominal_not_measured_seconds')
    windows=select_windows(views,ShortScan.centered_cone(s['n_detector_cols']*s['d_detector_col_mm'],s['dsd_mm']),phases)
    if any(w.status!='ok' for w in windows):raise ValueError('Original time window unavailable')
    hist,counts=zip(*(window_metadata(w.groups,w.indices,gates,phases) for w in windows))
    return windows,np.stack(hist),np.stack(counts)

def gate_mixture_contrast_weights(histograms,targets,regularization=.1,max_l1=2.):
    """Bounded zero-mean contrast of existing mixed windows, not phase PAR.

    A ridge inverse of the observed ECG mixture matrix is used only to build
    a contrast feature. It never changes the measured view groups or claims
    to isolate a true source-phase contribution.
    """
    if histograms.ndim!=3 or histograms.shape[1]!=WINDOW_COUNT or regularization<=0 or max_l1<=0:raise ValueError('Invalid gate mixture')
    k,j,t=histograms.shape;ids=torch.as_tensor(targets,device=histograms.device,dtype=torch.long)
    if ids.shape!=(k,) or bool(((ids<0)|(ids>=t)).any()):raise ValueError('Invalid contrast targets')
    with torch.autocast(histograms.device.type,enabled=False):
        h=histograms.float();h=h-h.mean(1,keepdim=True);one=F.one_hot(ids,t).float()-1/t
        eye=torch.eye(t,device=h.device,dtype=torch.float32)[None];a=h.transpose(1,2)@h+regularization*eye
        w=(h@torch.linalg.solve(a,one[...,None])).squeeze(-1);w=w-w.mean(1,keepdim=True)
        return w*(max_l1/w.abs().sum(1,keepdim=True).clamp_min(max_l1))

class TimeWindowBank:
    def __init__(self,path,scan,provenance):
        self.path=Path(path);self.scan=scan
        with h5py.File(self.path,'r') as f:
            m=json.loads(f.attrs['recipe']);self.meta=m
            if set(f)!=WINDOW_FIELDS or m['schema']!=WINDOW_SCHEMA or m['partition']!='contiguous_acquisition_time_only' or m['case']!=scan.cid or m['split']!=scan.split or scan.split not in ('train','val') or m['parent_sha256']!=provenance['checkpoint_sha256'] or m['calibration_sha256']!=provenance['calibration_sha256'] or m['phases']!=list(scan.phases) or m['core']!=list(CORE):raise ValueError('Invalid original time-window bank')
            self.origins=tuple(tuple(x) for x in f['origins'][:]);self.hist=f['histograms'][:];self.counts=f['counts'][:]
            k,t=len(self.origins),len(scan.phases)
            if self.origins!=tuple(scan.fixed) or f['raw_full'].shape!=(k,*CORE) or any(f[x].shape!=(k,t,WINDOW_COUNT,*CORE) for x in ('short','full')) or self.hist.shape!=(t,WINDOW_COUNT,t) or self.counts.shape!=(t,WINDOW_COUNT) or (self.counts<=0).any() or not np.allclose(self.hist.sum(2),1,atol=1e-6):raise ValueError('Time-window bank shape/mixture mismatch')
        self.lookup={o:i for i,o in enumerate(self.origins)}
    def read(self,origin):
        i=self.lookup[tuple(origin)]
        with h5py.File(self.path,'r') as f:
            return dict(raw_full=f['raw_full'][i].astype(np.float32),short=f['short'][i],full=f['full'][i],histograms=self.hist,counts=self.counts)

def pack_time_window_bank(scan,source_case,cache_root,out,provenance):
    if scan.split not in ('train','val'):raise ValueError('Only train/val bank packing')
    out=Path(out);source=Path(source_case);cache=Path(cache_root)/scan.cid
    if out.exists():return TimeWindowBank(out,scan,provenance)
    with h5py.File(source/'paired.h5','r') as f:meta=json.loads(f.attrs['metadata_json'])
    with h5py.File(source/'projections.h5','r') as f:
        angles=f['angles_rad'][:];gate=f['state_label'][:] # acquisition ECG metadata, not raw rays or source-phase PAR
    windows,hist,counts=observed_windows(meta,angles,gate);phases=tuple(meta['phase_labels']);n=len(angles)
    if phases!=scan.phases:raise ValueError('Phase labels differ')
    paths=sorted(cache.glob('patch_*'));k=len(paths);t=len(phases)
    if k!=len(scan.fixed):raise ValueError('Original patch count differs')
    recipe=dict(schema=WINDOW_SCHEMA,partition='contiguous_acquisition_time_only',case=scan.cid,split=scan.split,phases=list(phases),core=list(CORE),views=n,gate_metadata='observed_ECG_gate_indices',parent_sha256=provenance['checkpoint_sha256'],calibration_sha256=provenance['calibration_sha256'],paired_stat=stat(source/'paired.h5'),projection_stat=stat(source/'projections.h5'))
    temp=out.with_suffix('.partial')
    with h5py.File(temp,'w') as f:
        f.attrs['recipe']=json.dumps(recipe,sort_keys=True);f.create_dataset('origins',data=np.asarray(scan.fixed,np.int64));f.create_dataset('histograms',data=hist);f.create_dataset('counts',data=counts)
        raw=f.create_dataset('raw_full',shape=(k,*CORE),dtype='float32',chunks=(1,*CORE),compression='lzf')
        ds={x:f.create_dataset(x,shape=(k,t,WINDOW_COUNT,*CORE),dtype='float16',chunks=(1,1,WINDOW_COUNT,*CORE),compression='lzf') for x in ('short','full')}
        for i,path in enumerate(paths):
            c=json.loads((path/'cache.json').read_text())
            if tuple(c['origin_zyx'])!=scan.fixed[i] or c['case_id']!=scan.cid or c['grid']['shape']!=list(CORE) or c['recipe']['paired_stat']!=recipe['paired_stat'] or c['recipe']['projection_stat']!=recipe['projection_stat']:raise ValueError('Original PAR cache provenance mismatch')
            raw[i]=np.load(path/'full_fdk.npy',allow_pickle=False)/SCALE
            for j,(label,w) in enumerate(zip(phases,windows)):
                pr=path/f'phase_{label:02d}';m=json.loads((pr/'metadata.json').read_text())['window']
                if tuple(m['indices'])!=w.indices or tuple(tuple(g) for g in m['groups'])!=w.groups or m['phase']!=label:raise ValueError('Not the original time-window computation')
                arrays={x:np.load(pr/f'{x}_contributions.npy',allow_pickle=False) for x in ('short','full')}
                if any(a.shape!=(WINDOW_COUNT,*CORE) or not np.isfinite(a).all() for a in arrays.values()):raise ValueError('Invalid original PAR arrays')
                sf=np.load(pr/'short_fdk.npy',allow_pickle=False)
                if not np.allclose(arrays['short'].sum(0),sf,rtol=.001,atol=1e-5):raise ValueError('Original short PAR additivity mismatch')
                for x in arrays:ds[x][i,j]=(arrays[x]/SCALE).astype(np.float16)
        f.flush()
    temp.replace(out);return TimeWindowBank(out,scan,provenance)

class TimeWindowPARRefiner(nn.Module):
    """Mixed-window feature adapter over a frozen observed fine reconstruction.

    The ECG histogram produces expected *observed image* mixtures, not source
    phase PARs. The network learns a bounded residual on the target grid and
    never assigns a unique motion field to a mixed time window.
    """
    def __init__(self,width=24,window_width=12,max_residual=.25,architecture='mixed'):
        super().__init__()
        if min(width,window_width)<4 or max_residual<=0 or architecture not in ('mixed','highres','highres_mix'):raise ValueError('Invalid adapter architecture')
        self.max_residual=float(max_residual);self.architecture=architecture
        self.window_encoder=nn.Sequential(SpatialBlock(15,window_width),ResidualBlock(window_width),ResidualBlock(window_width))
        self.window_gate=nn.Conv3d(window_width,1,1)
        self.residual_net=ResidualUNet(19+3*window_width+(2*WINDOW_COUNT if architecture in ('highres','highres_mix') else 0)+(4 if architecture=='highres_mix' else 0),width)
    def forward(self,parent,sparse,static,base,raw_full,short,full,histograms,counts,views,targets,coords):
        if parent.ndim!=4 or sparse.shape!=parent.shape or static.shape!=parent.shape[1:] or raw_full.shape!=static.shape or coords.shape!=(3,*static.shape):raise ValueError('Bad observed image geometry')
        t,*shape=parent.shape;k=len(targets);idx=torch.as_tensor(targets,device=parent.device,dtype=torch.long)
        if base.shape!=(k,*shape) or short.shape!=(k,WINDOW_COUNT,*shape) or full.shape!=short.shape or histograms.shape!=(k,WINDOW_COUNT,t) or counts.shape!=(k,WINDOW_COUNT) or views<1:raise ValueError('Bad original contiguous-window observation')
        if bool((counts<=0).any()) or not torch.allclose(histograms.float().sum(2),torch.ones_like(counts,dtype=torch.float32),atol=1e-5):raise ValueError('Bad ECG mixture metadata')
        parent,sparse,static,base,raw_full,short,full,histograms,counts,coords=(x.float() for x in (parent,sparse,static,base,raw_full,short,full,histograms,counts,coords))
        p=parent[idx];s=sparse[idx];st=static.expand_as(p);mp=parent.mean(0);ms=sparse.mean(0);ps=(parent.var(0,unbiased=False)+1e-8).sqrt();ss=(sparse.var(0,unbiased=False)+1e-8).sqrt();shortsum=short.sum(1)
        # Counts only normalize original FDK partial contributions; they never create phase contributions.
        f=full*(views/counts)[...,None,None,None];q=short*(counts.sum(1,keepdim=True)/counts)[...,None,None,None]
        mixp=torch.einsum('kjt,tzyx->kjzyx',histograms,parent);mixs=torch.einsum('kjt,tzyx->kjzyx',histograms,sparse)
        pos=(torch.arange(t,device=parent.device)[None]-idx[:,None]).float()/max(t,1)
        target_fraction=histograms.gather(2,idx[:,None,None].expand(k,WINDOW_COUNT,1)).squeeze(2)
        cos=(histograms*torch.cos(pos[:,None]*2*torch.pi)).sum(2);sin=(histograms*torch.sin(pos[:,None]*2*torch.pi)).sum(2)
        rel=torch.linspace(-1,1,WINDOW_COUNT,device=parent.device)[None].expand(k,-1)
        md=torch.stack((target_fraction,cos,sin,rel,counts/counts.mean(1,keepdim=True),counts/views,1-histograms.square().sum(2)),2)[...,None,None,None].expand(k,WINDOW_COUNT,7,*shape)
        pix=torch.stack((torch.asinh(f),torch.asinh(q),torch.asinh((f-raw_full)*2),torch.asinh((q-shortsum[:,None])*2),
                         (mixp-p[:,None])*8,(mixs-s[:,None])*4,p[:,None].expand_as(f),st[:,None].expand_as(f)),2)
        x=torch.cat((pix,md),2).flatten(0,1).clamp(-8,8)
        low=tuple(max(2,(n+1)//2) for n in shape);h=self.window_encoder(F.adaptive_avg_pool3d(x,low));w=self.window_gate(h).reshape(k,WINDOW_COUNT,*low).float().softmax(1)
        h=h.reshape(k,WINDOW_COUNT,-1,*low).float();ctx=torch.cat(((h*w[:,:,None]).sum(1),h.mean(1),h.amax(1)),1)
        ctx=F.interpolate(ctx,size=shape,mode='trilinear',align_corners=False)
        phase=(2*idx.float()/max(t-1,1)-1)[:,None,None,None].expand_as(p);raw=raw_full.expand_as(p)
        hp=lambda v:highpass(v[:,None])[:,0]
        main=torch.stack((base,p,s,st,(base-p)*8,(s-p)*4,(st-p)*4,(mp-p)*8,(ms-s)*4,ps.expand_as(p)*8,ss.expand_as(p)*4,raw,shortsum,(shortsum-raw)*4,hp(base),phase),1)
        feat=torch.cat((main,coords[None].expand(k,*coords.shape),ctx),1)
        if self.architecture in ('highres','highres_mix'):
            # Preserve the original window-specific fine detail in addition to
            # the learned mixture context. No phase-based regrouping occurs.
            direct=torch.cat((torch.asinh((f-raw_full)*2),torch.asinh((q-shortsum[:,None])*2)),1)
            feat=torch.cat((feat,direct),1)
        if self.architecture=='highres_mix':
            contrasts=[]
            for reg in (.05,.2):
                weight=gate_mixture_contrast_weights(histograms,idx,reg)[...,None,None,None]
                contrasts.extend((torch.asinh(((f-raw_full)*weight).sum(1)*2),torch.asinh(((q-shortsum[:,None])*weight).sum(1)*2)))
            feat=torch.cat((feat,torch.stack(contrasts,1)),1)
        delta=self.max_residual*torch.tanh(self.residual_net(feat)[:,0].float())
        return base+delta

def initialize_gate_contrast_extension(model,source):
    if model.architecture!='highres_mix':raise ValueError('Expected gate contrast extension')
    cur=model.state_dict();expand={'residual_net.stem.weight','residual_net.direct.weight'}
    if set(cur)!=set(source):raise ValueError('Wrong adapter state')
    for k in cur:
        if k in expand:
            if cur[k].shape[1]!=source[k].shape[1]+4 or cur[k].shape[:1]+cur[k].shape[2:]!=source[k].shape[:1]+source[k].shape[2:]:raise ValueError('Wrong expanded input shape')
            cur[k].zero_();cur[k][:,:source[k].shape[1]].copy_(source[k])
        else:
            if cur[k].shape!=source[k].shape:raise ValueError('Wrong adapter shape')
            cur[k]=source[k]
    model.load_state_dict(cur,strict=True)

class FullTimeWindowSource:
    """Reproduce the original acquisition-time bins on the whole scanner grid.

    Raw measured rays are used only by the fixed FDK preprocessing, not by the
    trained adapter. The paired file is read solely for observed grid metadata.
    """
    def __init__(self,case_dir):
        from dataclasses import asdict
        from .bridge import Grid
        from .tigre_fdk import TigreFDK
        case_dir=Path(case_dir)
        with h5py.File(case_dir/'paired.h5','r') as f:
            meta=json.loads(f.attrs['metadata_json']);shape=tuple(f['prior'].shape)
        with h5py.File(case_dir/'projections.h5','r') as f:
            angles=f['angles_rad'][:];gates=f['state_label'][:];self.projections=f['mixed_line_integral'][:].astype(np.float32,copy=False)
        if not np.isfinite(self.projections).all():raise ValueError('Nonfinite measured projections')
        self.windows,self.histograms,self.counts=observed_windows(meta,angles,gates)
        self.phases=tuple(meta['phase_labels']);self.views=len(angles);self.shape=shape;self.angles=angles
        s=meta['original_reconstruction_config']['settings'];spacing=np.asarray(meta['output_spacing_zyx_mm'])
        grid=Grid.diagonal(shape,spacing,tuple(-(np.asarray(shape)-1)*spacing/2))
        radii=[s['n_detector_cols']*s['d_detector_col_mm']*s['dso_mm']/s['dsd_mm']/2-s['fov_mask_shrink_pixels']/2*d for d in spacing[1:]]
        spec={'grid':asdict(grid),'detector_shape_vu':list(self.projections.shape[1:]),'detector_spacing_vu_mm':[s['d_detector_row_mm'],s['d_detector_col_mm']],
              'dso_mm':s['dso_mm'],'dsd_mm':s['dsd_mm'],'padding_vu':[s['padding_row_pixels'],s['padding_col_pixels']],'fov_radius_yx_mm':radii}
        self.backend,_=TigreFDK.from_manifest(spec)
        self.weighted=self.backend.preprocess(self.projections,self.angles,short=False)
        self.raw_full=self.backend.backproject(self.weighted,np.arange(self.views))/SCALE
    def phase(self,index,progress=None):
        w=self.windows[index];inds=np.asarray(w.indices,dtype=int)
        weighted_short=self.backend.preprocess(self.projections[inds],self.angles[inds],short=True)
        short=np.empty((WINDOW_COUNT,*self.shape),np.float16);full=np.empty_like(short)
        for j,group in enumerate(w.groups):
            g=np.asarray(group,dtype=int)
            full[j]=(self.backend.backproject(self.weighted,g)/SCALE).astype(np.float16)
            short[j]=(self.backend.backproject(weighted_short,g-inds[0])/SCALE).astype(np.float16)
            if progress:progress(j+1,WINDOW_COUNT)
        return short,full

@torch.no_grad()
def predict_time_window_volume(model,source,arrays,base,*,core=CORE,overlap=(0,0,0),device='cuda',amp=True,progress=None):
    """Apply the original-window adapter with exactly its training core geometry."""
    from .phase_inference_v2 import tile_origins
    if set(arrays)!={'parent','sparse','static'}:raise ValueError('Only observed image arrays permitted')
    parent,sparse,static=(arrays[k] for k in ('parent','sparse','static'))
    if parent.ndim!=4 or sparse.shape!=parent.shape or base.shape!=parent.shape or static.shape!=parent.shape[1:] or source.shape!=static.shape or len(source.phases)!=len(parent):raise ValueError('Inconsistent full window geometry')
    if tuple(core)!=CORE:raise ValueError('Original time-window core must equal the training core')
    shape=static.shape;origins=list(tile_origins(shape,core,overlap));n=len(origins);denom=np.zeros(shape,np.float32)
    for o in origins:denom[tuple(slice(a,a+b) for a,b in zip(o,core))]+=1
    if np.any(denom<=0):raise ValueError('Uncovered output')
    result=np.zeros_like(base,dtype=np.float32);dev=torch.device(device);model.eval()
    for i in range(len(parent)):
        short,full=source.phase(i,progress=(lambda j,k:progress('par',i,j,k)) if progress else None)
        hist=torch.as_tensor(source.histograms[i:i+1],device=dev);counts=torch.as_tensor(source.counts[i:i+1],device=dev)
        for j,o in enumerate(origins):
            r=tuple(slice(a,a+b) for a,b in zip(o,core));seq=(slice(None),*r)
            p,s,st,raw,co=(torch.as_tensor(np.ascontiguousarray(x),device=dev) for x in (parent[seq],sparse[seq],static[r],source.raw_full[r],coordinates(r,shape)))
            b=torch.as_tensor(np.ascontiguousarray(base[(slice(i,i+1),*r)]),device=dev)
            sp=torch.as_tensor(np.ascontiguousarray(short[seq][None]),device=dev);fp=torch.as_tensor(np.ascontiguousarray(full[seq][None]),device=dev)
            with torch.autocast(dev.type,dtype=torch.float16,enabled=amp and dev.type=='cuda'):
                pred=model(p,s,st,b,raw,sp,fp,hist,counts,source.views,[i],co)
            delta=(pred-b)[0].float()
            if not torch.isfinite(delta).all():raise FloatingPointError('Nonfinite original-window correction')
            result[(i,*r)]+=delta.cpu().numpy()
            if progress:progress('tile',i,j+1,n)
        del short,full
    result/=denom[None];return result

EXTRA_WINDOW_SCHEMA='observed_contiguous_time_window_par_extra_train_v1'

class ExtraTimeWindowBank:
    """Additional spatial cores of the same original measured time windows.

    Only a deterministic subset of target gates is materialized. This is train
    only; it does not alter window group membership or validation crops.
    """
    def __init__(self,path,scan,provenance):
        self.path=Path(path)
        with h5py.File(path,'r') as f:
            m=json.loads(f.attrs['recipe']);self.meta=m
            if set(f)!=WINDOW_FIELDS|{'targets'} or m['schema']!=EXTRA_WINDOW_SCHEMA or m['partition']!='contiguous_acquisition_time_only' or m['split']!='train' or scan.split!='train' or m['case']!=scan.cid or m['phases']!=list(scan.phases) or m['parent_sha256']!=provenance['checkpoint_sha256'] or m['calibration_sha256']!=provenance['calibration_sha256'] or m['core']!=list(CORE):raise ValueError('Invalid extra original-window training bank')
            self.origins=tuple(tuple(x) for x in f['origins'][:]);self.targets=tuple(int(x) for x in f['targets'][:]);self.hist=f['histograms'][:];self.counts=f['counts'][:]
            n,k,t=len(self.origins),len(self.targets),len(scan.phases)
            if not n or len(set(self.origins))!=n or not set(self.origins)<=set(scan.origins) or set(self.origins)&set(scan.fixed) or not k or len(set(self.targets))!=k or min(self.targets)<0 or max(self.targets)>=t or f['raw_full'].shape!=(n,*CORE) or any(f[x].shape!=(n,k,WINDOW_COUNT,*CORE) for x in ('short','full')) or self.hist.shape!=(k,WINDOW_COUNT,t) or self.counts.shape!=(k,WINDOW_COUNT) or (self.counts<=0).any() or not np.allclose(self.hist.sum(2),1,atol=1e-6):raise ValueError('Invalid extra window shape/mix')
        self.lookup={o:i for i,o in enumerate(self.origins)}
    def read(self,origin):
        i=self.lookup[tuple(origin)]
        with h5py.File(self.path,'r') as f:return dict(raw_full=f['raw_full'][i].astype(np.float32),short=f['short'][i],full=f['full'][i],histograms=self.hist,counts=self.counts,window_targets=self.targets)

def pack_extra_time_window_bank(scan,source_case,out,provenance,origins,targets,progress=None):
    out=Path(out);source=Path(source_case);origins=tuple(origins);targets=tuple(targets)
    if scan.split!='train' or not origins or not targets or not set(origins)<=set(scan.origins) or set(origins)&set(scan.fixed):raise ValueError('Additional windows are train only')
    if out.exists():return ExtraTimeWindowBank(out,scan,provenance)
    src=FullTimeWindowSource(source);n,k=len(origins),len(targets)
    if src.phases!=scan.phases:raise ValueError('Acquisition gate mismatch')
    recipe=dict(schema=EXTRA_WINDOW_SCHEMA,partition='contiguous_acquisition_time_only',case=scan.cid,split='train',phases=list(scan.phases),core=list(CORE),views=src.views,gate_metadata='observed_ECG_gate_indices',parent_sha256=provenance['checkpoint_sha256'],calibration_sha256=provenance['calibration_sha256'],paired_stat=stat(source/'paired.h5'),projection_stat=stat(source/'projections.h5'))
    regions=[tuple(slice(a,a+b) for a,b in zip(o,CORE)) for o in origins]
    temp=out.with_suffix('.partial')
    with h5py.File(temp,'w') as f:
        f.attrs['recipe']=json.dumps(recipe,sort_keys=True);f.create_dataset('origins',data=np.asarray(origins,np.int64));f.create_dataset('targets',data=np.asarray(targets,np.int64));f.create_dataset('histograms',data=src.histograms[list(targets)]);f.create_dataset('counts',data=src.counts[list(targets)])
        f.create_dataset('raw_full',data=np.stack([src.raw_full[r] for r in regions]),compression='lzf')
        ds={x:f.create_dataset(x,shape=(n,k,WINDOW_COUNT,*CORE),dtype='float16',chunks=(1,1,WINDOW_COUNT,*CORE),compression='lzf') for x in ('short','full')}
        for j,t in enumerate(targets):
            short,full=src.phase(t)
            for i,r in enumerate(regions):
                seq=(slice(None),*r);q=short[seq];p=full[seq]
                if not np.isfinite(q).all() or not np.isfinite(p).all():raise ValueError('Nonfinite additional observed PAR')
                ds['short'][i,j]=q;ds['full'][i,j]=p
            del short,full
            if progress:progress(j+1,k,t)
        f.flush()
    temp.replace(out);return ExtraTimeWindowBank(out,scan,provenance)
