"""Forward-project native cardiac CT phases with timing derived from the real projection series."""
import argparse
import csv
import json
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
import scipy.ndimage as nd
import SimpleITK as sitk
import tifffile as tf
import torch
import torch.nn.functional as F

from preview_b_motion import (CASE, ROOT, SETTINGS, SOURCE, SPACING, SHAPE, TigreTool,
    calibrated_volume, nominal_geometry, measured_geometry, select_geo, detector_logs,
    load_series_settings, reconstruct_prior, apply_reconstruction_calibration, load_series_calibration)

OLD=ROOT/'outputs/b_region_motion_noise/Control_2_7556'
MODEL=ROOT/'outputs/round1_noise_matched'/CASE/'run.json'
OUT=ROOT/'outputs/b_region_real_timed_heart/Control_2_7556'
GATE=SOURCE/'cardiac_cycles_projection_review'
SUB=6


def read_rows(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def source_data(src,base):
    bounds=[]
    for p in (1,5):
        lab=np.asanyarray(nib.load(src/f'IM{p:05}_mask.nii.gz').dataobj)
        bounds.append(np.array([[ids[0],ids[-1]+1] for axis in range(3)
                                for ids in [np.where(np.any(lab>0,axis=tuple(i for i in range(3) if i!=axis)))[0]]]))
    pad=np.ceil(22/base.dVoxel).astype(int)
    start=np.maximum(0,np.min(bounds,axis=0)[:,0]-pad)
    stop=np.minimum(base.nVoxel,np.max(bounds,axis=0)[:,1]+pad)
    sl=tuple(slice(i,j) for i,j in zip(start,stop))
    label=[np.asarray(nib.load(src/f'IM{p:05}_mask.nii.gz').dataobj[sl]) for p in (1,5)]
    envelope=nd.distance_transform_edt(~((label[0]==2)|(label[1]==2)),sampling=base.dVoxel)<=4.
    z=np.arange(start[0],stop[0])[:,None,None]
    core=envelope&(z>=345)&(z<=435)
    phases=[]; filling=[]
    for p in range(1,12):
        image=nib.load(src/f'IM{p:05}_ct.nii.gz')
        if tuple(image.shape)!=tuple(base.nVoxel) or not np.allclose(np.array(image.header.get_zooms())*1.5,base.dVoxel):
            raise ValueError(f'Source grid mismatch in phase {p}')
        hu=np.array(image.dataobj[sl],dtype=np.float32)
        filling.append(float(np.mean(np.clip((hu[core]-350)/400,0,1))))
        phases.append(hu)
    taper=np.ones(phases[0].shape,dtype='f4')
    for k,(n,pitch) in enumerate(zip(taper.shape,base.dVoxel)):
        d=np.full(n,14.)
        if start[k]>0: d=np.minimum(d,np.arange(n)*pitch)
        if stop[k]<base.nVoxel[k]: d=np.minimum(d,np.arange(n)[::-1]*pitch)
        v=(.5-.5*np.cos(np.pi*np.clip(d/14,0,1)))
        shape=[1,1,1];shape[k]=n
        taper*=v.reshape(shape)
    if any(taper[l>0].min()<.999 for l in label):
        raise ValueError('A reference heart mask intersects the taper')
    return start,phases,taper,(label[0]>0)|(label[1]>0),np.array(filling)


def timed_phase(filling):
    rows=read_rows(GATE/'frame_map.csv'); cycles=read_rows(GATE/'cycles.csv')
    if [int(r['frame0']) for r in rows]!=list(range(600)):
        raise ValueError('Incomplete real timing')
    def col(key): return np.array([float(r[key]) for r in rows])
    time=col('time_from_first_dicom_tag_s')
    reliable=np.array([r['confidence']=='high' for r in rows])
    period=np.median([float(r['duration_dicom_s']) for r in cycles if r['confidence']=='high'])
    edge=col('apex_edge_detrended_px')
    low,high=np.percentile(edge[reliable],[5,95])
    observed=np.clip((edge-low)/(high-low),0,1)
    # Follow the native sequence around the closed cycle. The two labelled masks
    # and intermediate CTs determine which portion grows and which portion shrinks.
    count=176
    states=np.arange(count)
    phase=states*len(filling)/count
    proxy=np.interp(phase,np.arange(len(filling)),filling,period=len(filling))
    proxy=(proxy-proxy.min())/np.ptp(proxy)
    cost=(observed[:,None]-proxy[None,:])**2
    events={}
    for r in cycles:
        weight={'high':1.,'moderate':.12,'low':0.,'partial':0.}[r['confidence']]
        if weight==0: continue
        for key,target in [('start_min_frame0',proxy.argmin()),('representative_max_frame0',proxy.argmax()),('next_min_frame0',proxy.argmin())]:
            if r[key]:
                k=int(r[key]); events[k]=(target,max(events.get(k,(0,0))[1],weight))
    for k,(target,weight) in events.items():
        dist=abs((states-target+count/2)%count-count/2)/count
        cost[k]+=weight*(dist/.055)**2
    best=cost[0].copy()
    steps=np.zeros((len(rows),count),int)
    for k,dt in enumerate(np.diff(time),1):
        expected=count*dt/period
        choices=np.arange(max(0,int(.40*expected)),max(2,int(np.ceil(2.2*expected)))+1)
        scores=np.array([np.roll(best,d)+.075*((d-expected)/max(1,expected))**2 for d in choices])
        idx=scores.argmin(axis=0)
        best=scores[idx,states]+cost[k];steps[k]=choices[idx]
    selected=np.empty(len(rows),int);selected[-1]=np.argmin(best)
    for k in range(len(rows)-1,0,-1):
        selected[k-1]=(selected[k]-steps[k,selected[k]])%count
    increments=steps[np.arange(len(rows)),selected]
    pred=proxy[selected]
    checks={}
    for r in cycles:
        if r['confidence']!='high': continue
        s,e=int(r['start_min_frame0']),int(r['next_min_frame0'])
        ss=slice(s,e)
        checks[r['cycle_id']]=dict(duration_s=float(time[e]-time[s]),cycles_traversed=float(increments[s+1:e+1].sum()/count),
            edge_correlation=float(np.corrcoef(edge[ss],pred[ss])[0,1]),
            flow_correlation=float(np.corrcoef(col('apex_flow_detrended_px')[ss],pred[ss])[0,1]))
    if not all(.88<v['cycles_traversed']<1.12 for v in checks.values()):
        raise ValueError(f'High-confidence beat skipped or repeated: {checks}')
    return phase[selected],time,edge,pred,checks,rows


def sitk_ct(hu,spacing):
    # Mild anti-aliasing for deformation estimation only; native CT is used for rendering.
    stride=np.maximum(1,np.rint(1.7/spacing).astype(int))
    sigma=.45*stride
    small=nd.gaussian_filter(np.clip(hu,-250,1350),sigma)[::stride[0],::stride[1],::stride[2]].copy()
    image=sitk.GetImageFromArray(small)
    image.SetSpacing(tuple((spacing*stride)[::-1].astype(float)))
    return image,stride


def displacement(fixed,moving,support):
    solver=sitk.DiffeomorphicDemonsRegistrationFilter()
    solver.SetNumberOfIterations(32);solver.SetStandardDeviations(1.25)
    field=solver.Execute(fixed,moving)
    after=sitk.Resample(moving,fixed,sitk.DisplacementFieldTransform(sitk.Image(field)),sitk.sitkLinear,-250.)
    a=sitk.GetArrayViewFromImage(fixed)[support]
    rms=lambda x:float(np.sqrt(np.mean((sitk.GetArrayViewFromImage(x)[support]-a)**2)))
    jac=sitk.GetArrayFromImage(sitk.DisplacementFieldJacobianDeterminant(field))[support]
    return sitk.GetArrayFromImage(field).astype('f4'),dict(before_HU=rms(moving),after_HU=rms(after),
            nonpositive_jacobian_fraction=float(np.mean(jac<=0)))


def render_pair(a,b,forward,backward,stride,spacing,device):
    shape=np.array(a.shape)
    def grid_for(s):
        axes=[torch.linspace(-1,1,int(n),device=device) for n in s]
        z,y,x=torch.meshgrid(*axes,indexing='ij')
        return torch.stack([x,y,z],dim=-1)[None]
    grid=grid_for(shape)
    def raw(data): return torch.from_numpy(np.ascontiguousarray(data)).to(device)[None,None]
    def native_field(data):
        coarse_grid=grid.clone()
        # Coarse samples begin at index zero and their last center may precede the native edge.
        ratio=(shape-1)/((np.array(data.shape[:3])-1)*stride)
        ratio=torch.tensor(ratio[::-1].copy(),dtype=torch.float32,device=device)
        coarse_grid=(coarse_grid+1)*ratio-1
        field=torch.from_numpy(np.ascontiguousarray(np.moveaxis(data,-1,0))).to(device)[None]
        dense=F.grid_sample(field,coarse_grid,padding_mode='border',align_corners=True)
        scale=2/((shape-1)*spacing)
        return dense*torch.tensor(scale[::-1].copy(),dtype=torch.float32,device=device)[None,:,None,None,None]
    f0,f1=raw(a),raw(b)
    d01,d10=native_field(forward),native_field(backward)
    def warp(vol,field,weight):
        pos=grid-weight*field.movedim(1,-1)
        for _ in range(2):
            disp=F.grid_sample(field,pos,padding_mode='border',align_corners=True)
            pos=grid-weight*disp.movedim(1,-1)
        return F.grid_sample(vol,pos,padding_mode='border',align_corners=True)
    for k in range(SUB):
        if not k: yield a; continue
        w=k/SUB
        out=(1-w)*warp(f0,d01,w)+w*warp(f1,d10,1-w)
        yield out[0,0].cpu().numpy()


def simulated_centers(angles,measured,cfg):
    z,y,x=np.mgrid[-5:6,-5:6,-5:6]
    marker=np.exp(-.5*(z*z+y*y+x*x)/1.3**2).astype('f4')
    geo=TigreTool.build_tigre_geometry(marker.shape,np.full(3,.65),cfg.n_detector,cfg.d_detector_mm,cfg.dso_mm,cfg.dsd_mm)
    geo.offOrigin=((np.array([225,138,142])-(SHAPE-1)/2)*SPACING).astype('f4')
    result=[]
    for ids in np.array_split(np.arange(len(angles)),12):
        buf=TigreTool.project_tigre(marker,select_geo(geo,measured,ids),angles[ids])
        for view in buf:
            total=view.sum()
            result.append([view.sum(axis=1)@np.arange(view.shape[0])/total,
                           view.sum(axis=0)@np.arange(view.shape[1])/total])
    return np.asarray(result)


def aligned_patch(view,center):
    y,x=np.mgrid[-44:45,-44:45]
    return nd.map_coordinates(view,[y+center[0],x+center[1]],order=1,mode='nearest')


def native_projections(work,stage):
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(6)
    cfg=load_series_settings(SETTINGS/'round1_heart_gt_settings.csv')[CASE]
    src=ROOT/'data/pig/AHFP-Round-1'/CASE
    base=nominal_geometry(src,cfg); spacing=np.array(base.dVoxel)
    angles,measured=measured_geometry(SOURCE,600)
    start,phases,taper,support,filling=source_data(src,base)
    phase,times,edge,pred,checks,rows=timed_phase(filling)
    anchors=np.arange(11*SUB)
    index=phase*SUB
    weights=np.maximum(0,1-np.abs((index[:,None]-anchors+len(anchors)/2)%len(anchors)-len(anchors)/2))
    if not np.allclose(weights.sum(axis=1),1): raise ValueError('Incomplete temporal coverage')
    coarse=[sitk_ct(a,spacing) for a in phases]
    stride=coarse[0][1]
    mask=support[::stride[0],::stride[1],::stride[2]]
    full=nib.load(src/'IM00001_ct.nii.gz')
    mu=calibrated_volume(np.asanyarray(full.dataobj),np.poly1d([1,0]),0,0,apply_air_threshold=False)
    ideal=TigreTool.project_tigre(mu,select_geo(base,measured,np.arange(600)),angles)
    del mu
    centers=simulated_centers(angles,measured,cfg)
    np.save(work/'patch_static.npy',np.array([aligned_patch(v,c) for v,c in zip(ideal,centers)]))
    shape=np.array(phases[0].shape)
    local=TigreTool.build_tigre_geometry(shape,spacing,cfg.n_detector,cfg.d_detector_mm,cfg.dso_mm,cfg.dsd_mm)
    local.offOrigin=(base.offOrigin+(start+(shape-1)/2-(base.nVoxel-1)/2)*spacing).astype('f4')
    device='cuda' if torch.cuda.is_available() else 'cpu'
    base_mu=TigreTool.hu_to_mu(phases[0])
    regs=[]; animation=[]
    center=(base.nVoxel-1)/2-base.offOrigin/spacing
    # Extract two cardiac sections on the reconstruction grid directly from the rendered HU volumes.
    yy,xx=np.meshgrid(np.arange(256),np.arange(256),indexing='ij')
    cy=center[1]+(yy-127.5)*SPACING[1]/spacing[1]-start[1]
    cx=center[2]+(xx-127.5)*SPACING[2]/spacing[2]-start[2]
    for i,a in enumerate(phases):
        j=(i+1)%len(phases)
        f,logf=displacement(coarse[i][0],coarse[j][0],mask)
        b,logb=displacement(coarse[j][0],coarse[i][0],mask)
        regs.append([logf,logb])
        for sub,hu in enumerate(render_pair(a,phases[j],f,b,stride,spacing,device)):
            anchor=i*SUB+sub
            ids=np.flatnonzero(weights[:,anchor]>0)
            change=(TigreTool.hu_to_mu(hu)-base_mu)*taper
            if len(ids) and anchor:
                proj=TigreTool.project_tigre(change,select_geo(local,measured,ids),angles[ids])
                ideal[ids]+=proj*weights[ids,anchor,None,None].astype('f4')
            planes=[]
            for z in (225,340):
                cz=center[0]+(z-(SHAPE[0]-1)/2)*SPACING[0]/spacing[0]-start[0]
                planes.append(nd.map_coordinates(hu,[np.full(cy.shape,cz),cy,cx],order=1,mode='nearest'))
            animation.append(planes)
        print(f'Completed native phases {i+1} to {j+1}',flush=True)
    np.save(work/'motion_planes.npy',np.asarray(animation))
    with (stage/'view_phases.csv').open('w',newline='',encoding='utf8') as fh:
        w=csv.writer(fh);w.writerow(['frame0','dicom_time_s','real_segment','confidence','real_apex_edge_detrended_px','native_CT_phase_0based','sim_filling_normalized'])
        w.writerows((k,times[k],r['cycle_id'],r['confidence'],edge[k],phase[k],pred[k]) for k,r in enumerate(rows))
    metadata=dict(case=CASE,real_timing=str(GATE),source_filling_proxy=filling.tolist(),high_confidence_beats=checks,
                ct_registration=regs,ct_spacing_zyx=spacing.tolist(),motion_crop_start=start.tolist(),motion_crop_shape=shape.tolist(),
                substeps_per_pair=SUB,
                phase_method='Native 1..11 then 1. Relative filling tracks real detrended apex edge. High confidence anchors strongest, moderate weak, low and partial not anchored. Monotone path on DICOM timestamps with median high-confidence period prior.',
                motion_method='Bidirectional adjacent-phase 3D diffeomorphic demons for subphase morphing, native HU endpoints, whole cardiac neighborhood, 14 mm cosine taper in outer margin. Linear projection interpolation between substeps at identical view geometry.')
    return ideal,base,angles,measured,cfg,centers,metadata


def calibrated_fdk(proj,base,angles,measured,cfg):
    poly,*_=load_series_calibration(SETTINGS/'round1_heart_calibration.csv',CASE)
    vol,dx=reconstruct_prior(proj,base,angles,TigreTool(),padding_row_pixels=cfg.padding_row_pixels,
        padding_col_pixels=cfg.padding_col_pixels,fov_output_transverse_pixels=cfg.fov_output_pixels,
        fov_source_pixels=cfg.fov_source_pixels,fov_mask_diameter_shrink_pixels=cfg.fov_mask_shrink_pixels,
        measured_geometry=measured)
    vol=apply_reconstruction_calibration(vol,poly)
    if not np.allclose(dx,SPACING) or tuple(vol.shape)!=tuple(SHAPE) or not np.isfinite(vol).all(): raise ValueError('Invalid output')
    return vol,dx


def build_model(work,stage):
    ideal,base,angles,measured,cfg,centers,metadata=native_projections(work,stage)
    model=json.loads(MODEL.read_text('utf8'))
    validation={}
    for kind,proj,table in detector_logs(ideal,model):
        np.save(work/f'patch_{kind}.npy',np.array([aligned_patch(v,c) for v,c in zip(proj,centers)]))
        vol,dx=calibrated_fdk(proj,base,angles,measured,cfg)
        path=stage/f'heart_motion_{kind}.tif'
        tf.imwrite(path,vol,imagej=True,resolution=(1/dx[2],1/dx[1]),metadata={'axes':'ZYX','unit':'mm','spacing':dx[0]})
        if not np.array_equal(tf.memmap(path),vol): raise ValueError(path)
        validation[kind]=table
        print('Verified',kind,flush=True)
        del vol,proj
    metadata.update(noise_model=str(MODEL),noise_seed=model['seed'],detector_validation=validation)
    return metadata


def distal_motion(stage):
    """Track another boundary in the native CT, independent of the filling proxy used for timing."""
    src=ROOT/'data/pig/AHFP-Round-1'/CASE
    cfg=load_series_settings(SETTINGS/'round1_heart_gt_settings.csv')[CASE]
    base=nominal_geometry(src,cfg);spacing=base.dVoxel
    start=np.array([464,195,199]);sl=np.s_[464:555,195:275,199:269]
    mask=[np.asarray(nib.load(src/f'IM{i:05d}_mask.nii.gz').dataobj[sl])==2 for i in (1,5)]
    vicinity=nd.distance_transform_edt(~(mask[0]|mask[1]),sampling=spacing)<=3.
    def tip(blob):
        indices=np.nonzero(blob)
        distal=indices[0]>=np.percentile(indices[0],98)
        return start+np.array([c[distal].mean() for c in indices])
    landmarks=[]
    for i in range(1,12):
        a=np.asarray(nib.load(src/f'IM{i:05d}_ct.nii.gz').dataobj[sl],dtype=np.float32)
        bright=(nd.gaussian_filter(a,(1.3,.6,.6))>450)&vicinity
        lab,_=nd.label(bright)
        dominant=np.bincount(lab[4:12][bright[4:12]]).argmax()
        landmarks.append(tip(lab==dominant))
    points=np.asarray(landmarks)
    rows=read_rows(stage/'view_phases.csv')
    phase=np.array([float(r['native_CT_phase_0based']) for r in rows])
    dynamic=np.column_stack([np.interp(phase,np.arange(11),c,period=11) for c in points.T])
    angles,measured=measured_geometry(SOURCE,600)
    zz,yy,xx=np.mgrid[-5:6,-5:6,-5:6]
    marker=np.exp(-.5*(zz**2+yy**2+xx**2)/1.3**2).astype('f4')
    # Pad only the diagnostic detector in y so that truncated trajectories can be identified.
    pad=96
    geo=TigreTool.build_tigre_geometry(marker.shape,np.full(3,.65),[cfg.n_detector[0]+2*pad,cfg.n_detector[1]],cfg.d_detector_mm,cfg.dso_mm,cfg.dsd_mm)
    def detector_y(path):
        result=[]
        for ids in np.array_split(np.arange(600),12):
            g=select_geo(geo,measured,ids)
            g.offOrigin=np.asarray(base.offOrigin+(path[ids]-(base.nVoxel-1)/2)*spacing,dtype=np.float32)
            profiles=TigreTool.project_tigre(marker,g,angles[ids]).sum(axis=2)
            if np.any(profiles.sum(1)<=0): raise ValueError('Diagnostic landmark out of the padded detector')
            result.extend(profiles@np.arange(profiles.shape[1])/profiles.sum(axis=1)-pad)
        return np.array(result)
    pos=detector_y(dynamic); fixed=detector_y(np.broadcast_to(points[0],dynamic.shape))
    delta=pos-fixed
    real=read_rows(GATE/'frame_map.csv')
    edges=np.array([float(r['apex_edge_detrended_px']) for r in real])
    checks={}
    for c in read_rows(GATE/'cycles.csv'):
        if c['confidence']!='high':continue
        s=slice(int(c['start_min_frame0']),int(c['next_min_frame0']))
        sim=delta[s]; obs=edges[s]
        checks[c['cycle_id']]=dict(sim_px_p95_minus_p05=float(np.diff(np.percentile(sim,[5,95]))[0]),
            real_px_p95_minus_p05=float(np.diff(np.percentile(obs,[5,95]))[0]),
            inside_detector_fraction=float(np.mean((pos[s]>=0)&(pos[s]<cfg.n_detector[0]))),
            signed_correlation=float(np.corrcoef(sim,obs)[0,1]))
    mask_delta=(tip(mask[1])-tip(mask[0]))*spacing
    measured_delta=(points[4]-points[0])*spacing
    with (stage/'distal_motion.csv').open('w',newline='',encoding='utf8') as out:
        writer=csv.writer(out);writer.writerow(['frame0','detector_row','row_minus_static_reference_px','real_apex_edge_px'])
        writer.writerows(zip(range(600),pos,delta,edges))
    return dict(phase1_to_phase5_mask_distal_delta_zyx_mm=mask_delta.tolist(),
                phase1_to_phase5_CT_distal_delta_zyx_mm=measured_delta.tolist(),per_cycle=checks,
                method='Distal high-attenuation chamber tip from native CT, projected with per-view geometry. Real measurement is silhouette apex, different subject and landmarks. Projection outside the physical detector is identified and is extrapolated.')


def edge_check(stage):
    """Measure the outward rebrightening following the main lumen-to-tissue drop."""
    imgs={k:tf.memmap(p) for k,p in [('static',OLD/'A_static.tif'),('shell',OLD/'B_motion.tif'),
          ('native',stage/'heart_motion_clean.tif'),('native_noisy',stage/'heart_motion_noisy.tif')]}
    angles=np.linspace(0,2*np.pi,180,endpoint=False)
    radius=np.arange(2,30,.25)
    y=138+np.sin(angles[:,None])*radius/SPACING[1];x=142+np.cos(angles[:,None])*radius/SPACING[2]
    results=[];textures=[]
    for z in range(222,229):
        planes={k:v[z] for k,v in imgs.items()}
        profiles={k:nd.gaussian_filter1d(nd.map_coordinates(v,[y,x],order=1),1.2,axis=1) for k,v in planes.items()}
        static=profiles['static']; slope=np.diff(static,axis=1)
        ge=(radius[:-1]>7)&(radius[:-1]<20)
        center=np.flatnonzero(ge)[0]+slope[:,ge].argmin(axis=1)
        rebounds={k:[] for k in ('static','shell','native')}
        for ray,edge in enumerate(center):
            outside=static[ray,edge+12:edge+30]
            # Exclude directions crossing a second bright vessel on the reference image.
            if static[ray,:10].mean()-outside.mean()<.008 or np.ptp(outside)>.0035:continue
            for name in rebounds:
                row=profiles[name][ray]
                ii=max(1,edge-16);jj=min(len(row)-27,edge+17)
                transition=ii+np.argmin(np.diff(row)[ii:jj])
                start=transition+2; stop=transition+21
                rebounds[name].append(max(0.,float(np.max(row[start+6:stop+6]-row[start:stop]))))
        if len(rebounds['static'])<30: raise ValueError('Insufficient isolated wall profiles')
        results.append(dict(z0=z,n=len(rebounds['static']),**{name:dict(p75=float(np.percentile(vals,75)),above_0015=float(np.mean(np.array(vals)>.0015))) for name,vals in rebounds.items()}))
        yy,xx=np.indices(planes['static'].shape)
        r=np.hypot(yy-138,xx-142)*SPACING[1]
        smooth=nd.gaussian_filter(planes['static'],1.5/SPACING[1])
        gy,gx=np.gradient(smooth,SPACING[1],SPACING[2])
        tissue=(r>=18)&(r<=34)&(smooth>.016)&(smooth<.029)&(np.hypot(gy,gx)<.00045)
        def hp(a): return a-nd.gaussian_filter(a,1.5/SPACING[1])
        def rms(a): return float(np.sqrt(np.mean(hp(a)[tissue]**2)))
        textures.append(dict(z0=z,n=int(tissue.sum()),motion=rms(planes['native']-planes['static']),noise=rms(planes['native_noisy']-planes['native'])))
    return dict(profiles=results,median_slice_p75={k:float(np.median([v[k]['p75'] for v in results])) for k in rebounds},
                median_slice_fraction_above_0015={k:float(np.median([v[k]['above_0015'] for v in results])) for k in rebounds},
                texture= textures,median_tissue_highpass_RMS={k:float(np.median([v[k] for v in textures])) for k in ('noise','motion')},
                method='180 radial profiles, static reference identifies non-overlapping wall sectors. Maximum outward increase over 1.5 mm within 0.5 to 5 mm after main gradient. Compare the 75th percentile per slice on seven native slices. Texture RMS measures matched paired differences in low-gradient tissue 18 to 34 mm from the centre.')


def local_motion_check(work,stage):
    from check_real_b_streaks import detector_centres
    from scipy.integrate import cumulative_trapezoid
    centers=detector_centres(SOURCE,[25,136,165])
    with tf.TiffFile(SOURCE/'proj_quality_check.tif') as f:
        real=np.array([aligned_patch(-np.log(np.maximum(page.asarray().astype('f4')-165,1)/65535.),c) for page,c in zip(f.pages,centers)])
    def trace(stack):
        a=nd.gaussian_filter(stack,(1.15,2.0,2.0))-nd.gaussian_filter(stack,(1.15,7.,7.))
        dt,dy,dx=np.gradient(a)
        y,x=np.mgrid[-44:45,-44:45]; keep=y*y+x*x<=31**2
        w=np.exp(-.5*(y[keep]**2+x[keep]**2)/16**2)
        velocity=[]
        for t in range(len(a)):
            design=np.column_stack([dx[t][keep],dy[t][keep],a[t][keep],np.ones(keep.sum())])
            obs=-dt[t][keep];ws=w.copy()
            for _ in range(3):
                weights=np.sqrt(ws)
                coef=np.linalg.lstsq(design*weights[:,None],obs*weights,rcond=None)[0]
                residual=obs-design@coef
                mad=1.4826*np.median(np.abs(residual-np.median(residual)))
                ws=w*np.minimum(1,1.5*max(mad,1e-6)/np.maximum(abs(residual),1e-8))
            velocity.append(coef[:2])
        position=cumulative_trapezoid(velocity,axis=0,initial=0)
        return position-nd.gaussian_filter1d(position,24,axis=0,mode='nearest')
    traces={k:trace(np.load(work/f'patch_{k}.npy',mmap_mode='r')) for k in ('static','clean','noisy')}
    traces['real']=trace(real)
    stats={}
    for cycle in read_rows(GATE/'cycles.csv'):
        if cycle['confidence']!='high': continue
        s=slice(int(cycle['start_min_frame0']),int(cycle['next_min_frame0']))
        vals={k:np.diff(np.percentile(v[s],[5,95],axis=0),axis=0)[0].tolist() for k,v in traces.items()}
        stats[cycle['cycle_id']]=vals
    with (stage/'local_projected_motion.csv').open('w',newline='',encoding='utf8') as f:
        out=csv.writer(f);out.writerow(['frame0']+[k+'_'+a+'_px' for k in traces for a in ('u','v')])
        out.writerows(np.column_stack([np.arange(len(real)),*traces.values()]))
    return dict(axes=['horizontal_detector_pixels','vertical_detector_pixels'],p95_minus_p05_per_cycle=stats,
                median_excursion={k:np.median([v[k] for v in stats.values()],axis=0).tolist() for k in traces},
                interpretation='Even the static control has appreciable apparent motion. Use this comparison to expose mismatches in projection behavior; the excursion ratio cannot calibrate anatomical displacement.',
                method='Same local optical flow on geometry-centered 89x89 log detector windows of the simulated and real central enhanced region. Includes overlapping tissues and residual angle dependence. Four image-derived high-confidence cycles only. P95-P05 in detector pixels, not 3D tissue displacement. Never used to choose the trajectory.')


def illustrations(work,stage):
    from PIL import Image,ImageDraw,ImageFont
    from matplotlib.font_manager import findfont,FontProperties
    face=findfont(FontProperties(family=['Microsoft YaHei','Noto Sans CJK SC','DejaVu Sans']))
    def font(pt): return ImageFont.truetype(face,pt)
    real=tf.memmap(SOURCE/'recon_quality_check_heart_fov137p14_right20pct.tif')[25]
    specs=[('静止心脏',OLD/'A_static.tif',OLD/'A_static_noisy.tif'),
           ('旧版 · 单独移动血池边界',OLD/'B_motion.tif',OLD/'B_motion_noisy.tif'),
           ('新版 · 整个心脏随实测节律运动',stage/'heart_motion_clean.tif',stage/'heart_motion_noisy.tif')]
    panel=236; gap=12; margin=16
    sheet=Image.new('RGB',(4*(panel+gap)+2*margin-gap,628),'white'); d=ImageDraw.Draw(sheet)
    def label(x,y,msg,size): d.text((x,y),msg,font=font(size),fill='#233844')
    label(margin,7,'血池边缘的第二道弧线从哪里来？',25)
    label(margin,46,'上排模拟未加噪，下排使用同一套投影噪声。各图视野 52 × 52 mm，灰度窗 0.009–0.039。',15)
    def panel_image(im,cy,cx,dx):
        rr=((np.arange(panel)+.5)/panel-.5)*52/dx
        y,x=np.meshgrid(cy+rr,cx+rr,indexing='ij')
        val=nd.map_coordinates(im,[y,x],order=0,mode='nearest')
        return Image.fromarray(np.uint8(np.clip((val-.009)/.030,0,1)*255))
    for k,(name,p,q) in enumerate(specs):
        col=margin+k*(panel+gap)
        label(col,79,name,15)
        for top,file in [(106,p),(352,q)]:
            sheet.paste(panel_image(tf.memmap(file)[225],138,145,SPACING[1]),(col,top))
    col=margin+3*(panel+gap)
    label(col,79,'真实采集 · 相邻两层',15)
    stack=tf.memmap(SOURCE/'recon_quality_check_heart_fov137p14_right20pct.tif')
    for top,img in [(106,real),(352,stack[26])]:
        sheet.paste(panel_image(img,136,168,120*.8/.7/256),(col,top))
    label(margin,599,'模拟取第 226 页，真实参考上、下分别为第 26、27 页；两份数据来自不同个体。',14)
    sheet.save(stage/'heart_edge_comparison.png')

    planes=np.load(work/'motion_planes.npy',mmap_mode='r')
    views=read_rows(stage/'view_phases.csv')
    selected=[r for r in views if r['real_segment']=='C06'][::2]
    durations=[]; frames=[]
    for n,row in enumerate(selected):
        phase=float(row['native_CT_phase_0based'])*SUB
        idx=int(np.floor(phase));frac=phase-idx
        sections=planes[idx]*(1-frac)+planes[(idx+1)%len(planes)]*frac
        page=Image.new('RGB',(620,362),'white'); pen=ImageDraw.Draw(page)
        pen.text((10,5),'同一个心搏中的两个心脏切面',font=font(22),fill='#233844')
        pen.text((10,41),'血池边界 · 第 226 页',font=font(15),fill='#233844')
        pen.text((320,41),'心腔与周围心肌 · 第 341 页',font=font(15),fill='#233844')
        for j,(im,cy,cx) in enumerate(zip(sections,[138,148],[143,138])):
            half=70 if j==0 else 104
            local=im[cy-half:cy+half,cx-half:cx+half]
            gray=np.uint8(np.clip((local+100)/1500,0,1)*255)
            page.paste(Image.fromarray(gray).resize((267,267),Image.Resampling.BILINEAR),(10+310*j,67))
        elapsed=float(row['dicom_time_s'])-float(selected[0]['dicom_time_s'])
        pen.text((10,338),f'模拟 CT 动画    C06   {elapsed:.2f} s / 1.03 s    ·    按真实投影时间播放',font=font(14),fill='#233844')
        frames.append(page)
        end=float(views[364]['dicom_time_s']) if n==len(selected)-1 else float(selected[n+1]['dicom_time_s'])
        durations.append((end-float(row['dicom_time_s']))*1000)
    # GIF durations are centiseconds; round cumulative time to prevent systematic playback drift.
    timing=np.diff(np.rint(np.r_[0,np.cumsum(durations)]/10)).astype(int)*10
    frames[0].save(stage/'heart_motion_C06.gif',save_all=True,append_images=frames[1:],duration=timing.tolist(),loop=0,disposal=2)


def finish(work,stage,metadata):
    metadata['edge_quality']=edge_check(stage)
    metadata['distal_tip_check']=distal_motion(stage)
    metadata['local_projection_check']=local_motion_check(work,stage)
    illustrations(work,stage)
    (stage/'parameters.json').write_text(json.dumps(metadata,indent=2,ensure_ascii=False),encoding='utf8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUT)
    dest=parser.parse_args().output
    if dest.exists(): raise FileExistsError(dest)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.heart_preview_',dir=dest.parent) as scratch:
        work=Path(scratch);stage=work/'result';stage.mkdir()
        finish(work,stage,build_model(work,stage))
        stage.rename(dest)


if __name__=='__main__':
    main()
