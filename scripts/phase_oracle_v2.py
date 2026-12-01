"""Offline reference-motion diagnostic. Never export GT-derived fields to deployment."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time
import numpy as np
import h5py
import torch
from torch.nn import functional as F
from rstar_marvel.bridge import Grid,PullField,compose_prior,indices
from rstar_marvel.case import ViewTable
from rstar_marvel.phase_v2 import contributions_by_phase,phase_partition
from rstar_marvel.prepare import Calibration,sum_error
from rstar_marvel.tigre_fdk import TigreFDK
from rstar_marvel.windows import ShortScan,select_windows

DATA=Path('/data2/liuyang/proj_2/rstar-marvel/data')

def load_patch(paired, p, origin, core, halo):
    with h5py.File(paired,'r') as f:
        meta=json.loads(f.attrs['metadata_json'])
        full_shape=np.array(f['prior'].shape)
        shape=np.minimum(np.array(core)+2*np.array(halo), full_shape)
        start=np.clip(np.array(origin)-np.array(halo),0,full_shape-shape)
        region=tuple(slice(int(a),int(a+b)) for a,b in zip(start,shape))
        center=tuple(slice(int(a),int(a+b)) for a,b in zip(np.array(origin)-start,core))
        sp=np.array(meta['output_spacing_zyx_mm'])
        grid=Grid.diagonal(tuple(full_shape),sp,tuple(-(full_shape-1)*sp/2)).subgrid(region)
        s=meta['original_reconstruction_config']['settings']
        radii=[s['n_detector_cols']*s['d_detector_col_mm']*s['dso_mm']/s['dsd_mm']/2-s['fov_mask_shrink_pixels']/2*d for d in sp[1:]]
        spec={'grid':asdict(grid),'detector_shape_vu':list(p.shape[1:]),
              'detector_spacing_vu_mm':[s['d_detector_row_mm'],s['d_detector_col_mm']],
              'dso_mm':s['dso_mm'],'dsd_mm':s['dsd_mm'],
              'padding_vu':[s['padding_row_pixels'],s['padding_col_pixels']],'fov_radius_yx_mm':radii}
        backend,_=TigreFDK.from_manifest(spec)
        labels=tuple(meta['phase_labels'])
        cal=Calibration(tuple(meta['calibration']['coefficients']),True)
        return grid,center,backend,labels,cal, f['prior'][region].astype('float32'), f['target'][(slice(None),*region)].astype('float32'), f['valid_mask'][(slice(None),*region)].astype(bool), s

def ref_fields(gt,roi,grid,target_index,steps=65,return_control=False):
    """Optimize smooth low-resolution pull fields against GT (diagnostic only).

    The GT match is evaluated before and after. The source/reference support
    and missing data are not used to change the reconstruction metric ROI.
    """
    shape=gt.shape[-3:]
    device=gt.device
    sizes=tuple(max(4,(n+2)//3) for n in shape)
    spacing=gt.new_tensor(np.diag(np.asarray(grid.affine)[:3,:3]).copy())
    # Coarse registration with smoothly trilinearly interpolated control grid.
    source=F.interpolate((gt/.02).unsqueeze(1),size=sizes,mode='trilinear',align_corners=False)
    target=source[target_index:target_index+1]
    valid=F.interpolate(roi[target_index:target_index+1,None].float(),size=sizes,mode='nearest')
    step=spacing*gt.new_tensor(shape)/gt.new_tensor(sizes)
    axes=[(torch.arange(n,device=device,dtype=gt.dtype)+.5)*2/n-1 for n in sizes]
    coord=torch.stack(torch.meshgrid(*axes,indexing='ij'),-1)
    control=tuple(max(2,(n+2)//3) for n in sizes)
    v=torch.zeros((len(gt),3,*control),device=device,requires_grad=True)
    opt=torch.optim.Adam([v],lr=.18)
    factor=(2/(step*gt.new_tensor(sizes))).reshape(1,1,1,1,3)
    not_self=torch.ones((len(gt),1,1,1,1),device=device)
    not_self[target_index]=0
    before=((source-target).square()*valid).sum((1,2,3,4))/valid.sum().clamp_min(1)
    for _ in range(steps):
        opt.zero_grad()
        d=F.interpolate(v,size=sizes,mode='trilinear',align_corners=False)*not_self
        coords=(coord[None]+d.movedim(1,-1)*factor).flip(-1)
        warped=F.grid_sample(source,coords,mode='bilinear',padding_mode='border',align_corners=False)
        data=((warped-target).square()*valid).mean()
        smooth=sum(torch.diff(d,dim=k).square().mean() for k in (2,3,4))
        penalty=.002*d.square().mean()+.04*smooth
        (data+penalty).backward()
        opt.step()
    with torch.no_grad():
        d=F.interpolate(v,size=sizes,mode='trilinear',align_corners=False)*not_self
        coords=(coord[None]+d.movedim(1,-1)*factor).flip(-1)
        warped=F.grid_sample(source,coords,mode='bilinear',padding_mode='border',align_corners=False)
        after=((warped-target).square()*valid).sum((1,2,3,4))/valid.sum().clamp_min(1)
        full=F.interpolate(v,size=shape,mode='trilinear',align_corners=False)*not_self
        result=(tuple(PullField(x,grid) for x in full),before.cpu().tolist(),after.cpu().tolist())
        if return_control:return (*result,(v*not_self).detach())
        return result

def psnr(pred,target,roi):
    err=(pred-target)[roi]
    mse=float(err.square().mean())
    return {'mse':mse,'psnr':float(10*np.log10(.05**2/max(mse,1e-20)))}

def run(args):
    torch.set_num_threads(4)
    assert torch.cuda.is_available()
    val=json.loads((DATA/'scan_split.json').read_text())['val']
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    for case in val[:args.cases]:
        started=time.monotonic()
        bank=DATA/'patch_cache'/case
        paths=sorted(bank.glob('patch_*'))[:args.patches]
        todo=[path for path in paths if not (out/f'{case}_{path.name}.json').exists()]
        if not todo: continue
        with h5py.File(DATA/'cases'/case/'projections.h5','r') as p:
            angles=p['angles_rad'][:]; view_labels=p['state_label'][:]
            projections=p['mixed_line_integral'][:]
        print('SCAN',case,'projection loaded',round(time.monotonic()-started,2),flush=True)
        weighted=None
        for path in todo:
            meta=json.loads((path/'cache.json').read_text())
            grid,center,backend,labels,cal,original,target,valid,s=load_patch(DATA/'cases'/case/'paired.h5',projections,meta['origin_zyx'],tuple(meta['grid']['shape']),args.halo)
            if weighted is None: weighted=backend.preprocess(projections,angles,short=False)
            raw=backend.backproject(weighted,np.arange(len(angles)))
            parts=contributions_by_phase(backend,weighted,view_labels,labels)
            parity=sum_error(original,cal(raw))
            additivity=sum_error(raw,parts.sum(0))
            if additivity.relative_l2>1e-4 or parity.relative_l2>.01:
                raise RuntimeError(f'FDK consistency failed: {parity}, {additivity}')
            views=ViewTable(range(len(angles)),np.arange(len(angles)),angles,view_labels)
            windows=select_windows(views,ShortScan.centered_cone(s['n_detector_cols']*s['d_detector_col_mm'],s['dsd_mm']),labels)
            gpu=lambda x:torch.as_tensor(np.ascontiguousarray(x),device='cuda')
            raw,parts,gt,roi=gpu(raw),gpu(parts),gpu(target),gpu(valid)
            static=cal(raw)
            # Need exact zero field equality before estimating fields.
            zero=PullField(torch.zeros(3,*grid.shape,device='cuda'),grid)
            identity,supp=compose_prior(raw,parts,[zero]*len(labels),grid,cal)
            if not torch.equal(identity,static) or not supp.all(): raise RuntimeError('Zero motion identity failed')
            rows=[]
            print('PATCH',path.name,'phase counts',[len(x) for x in phase_partition(view_labels,labels)],'halo shape',grid.shape,'parity',parity,'additivity',additivity,flush=True)
            for t in range(len(labels)) if args.phases=='all' else [0,len(labels)//2]:
                with torch.enable_grad():
                    fields,before,after=ref_fields(gt,roi,grid,t,steps=args.steps)
                mask=roi[t][center]
                if not mask.any(): continue
                with torch.no_grad():
                    row={'phase':labels[t], 'static':psnr(static[center],gt[t][center],mask),
                         'reference_match_before_mse':before,'reference_match_after_mse':after}
                    w=windows[t]
                    if w.status!='ok': raise RuntimeError('No short scan')
                    short_parts=contributions_by_phase(backend,weighted,view_labels,labels,subset=w.indices)
                    # Legacy time bins get their most common real source label as approximate reference field.
                    time_fields=[fields[labels.index(int(np.bincount(view_labels[list(g)]).argmax()))] for g in w.groups]
                    time_parts=np.stack([backend.backproject(weighted,g) for g in w.groups])
                    for name,ps,fs in [('time_window_dominant',time_parts,time_fields),('phase_short',short_parts,fields),('phase_full',parts,fields)]:
                        pred,support=compose_prior(raw,ps,fs,grid,cal)
                        safe=torch.where(support,pred,static)
                        coverage=float((support[center]&mask).sum()/mask.sum())
                        row[name]={**psnr(safe[center],gt[t][center],mask),'coverage':coverage}
                    mags=torch.stack([f.displacement_mm.norm(dim=0) for f in fields])
                    row['field_mean_mm']=float(mags.mean()); row['field_max_mm']=float(mags.max())
                rows.append(row)
                print('PHASE',labels[t],{k:round(row[k]['psnr'],3) for k in ('static','time_window_dominant','phase_short','phase_full')},'ref ratio',round(sum(after)/max(1e-10,sum(before)),3),flush=True)
            result={'case':case,'patch':path.name,'grid':asdict(grid),'core_origin':meta['origin_zyx'],'raw_sum_error':asdict(additivity),'prior_parity':asdict(parity),'rows':rows,'elapsed_s':time.monotonic()-started,'scope':'offline GT-derived reference motion, not deployment'}
            tmp=out/f'{case}_{path.name}.tmp'; tmp.write_text(json.dumps(result,indent=2,allow_nan=False));tmp.replace(out/f'{case}_{path.name}.json')
        del weighted,projections
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True);p.add_argument('--cases',type=int,default=6);p.add_argument('--patches',type=int,default=4)
    p.add_argument('--phases',choices=['two','all'],default='all');p.add_argument('--halo',type=int,nargs=3,default=(8,16,16));p.add_argument('--steps',type=int,default=65)
    run(p.parse_args())
