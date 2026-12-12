"""Paired-acquisition sensitivity tests for the right-sided streaks on real TIFF page 26."""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pydicom
import scipy.ndimage as nd
from scipy.signal import fftconvolve
import tifffile as tf
import tigre
import tigre.algorithms as algs

from simulate_real_projection_noise import ROOT, SOURCE, make_noisy

sys.path.insert(0, str(SOURCE.parent/'模拟与实测伪影对照'))
from projection_sensitivity import detector_centres, geometry

OUT=ROOT/'outputs/b_region_real_analysis'
DX=120*.8/.7/256
Z=25
REGIONS={'B':(135,161,201,231),'control_upper':(75,95,142,165),'control_left':(105,125,85,115)}


def reconstruct(data, angles_override=None):
    geo,angles=geometry(SOURCE,np.arange(600))
    if angles_override is not None:
        angles=angles_override
        geo.angles=angles
    return algs.fdk(data,geo,angles,filter='hann',dowang=False)


def band(volume,mode,offset_deg=0.):
    a=np.asarray(volume,dtype=np.float32)
    if mode=='fine':
        return a-nd.gaussian_filter(a,(0,1.5/DX,1.5/DX))
    # Long, almost horizontal lines extending from the enhanced centre to B.
    y,x=np.mgrid[-24:25,-24:25]*DX
    angle=np.arctan2(12,51)+np.deg2rad(offset_deg)
    along=x*np.cos(angle)+y*np.sin(angle)
    normal=y*np.cos(angle)-x*np.sin(angle)
    def kernel(width):
        k=np.exp(-.5*((along/2.6)**2+(normal/width)**2))
        return k/k.sum()
    filt=(kernel(.40)-kernel(1.60)).astype('f4')
    return fftconvolve(a,filt[None],mode='same',axes=(1,2))


def robust_sd(x):
    return 1.4826*np.median(abs(x-np.median(x)))


def metrics(slab):
    result={}
    for mode in ('fine','radial'):
        a=band(slab,mode)
        for name,(y0,y1,x0,x1) in REGIONS.items():
            result[mode+'_'+name]=float(np.median([robust_sd(im[y0:y1,x0:x1]) for im in a]))
    return result


def split_diagnostic(slab,half):
    d={}
    for mode in ('fine','radial'):
        h=band(half,mode); s=band(slab,mode)
        y0,y1,x0,x1=REGIONS['B']
        odd=(s+h)[:,y0:y1,x0:x1]; even=(s-h)[:,y0:y1,x0:x1]
        d[mode+'_B_even_odd_corr']=float(np.median([np.corrcoef(x.ravel(),y.ravel())[0,1] for x,y in zip(odd,even)]))
        d[mode+'_B_difference_ratio']=float(np.median([robust_sd(x[y0:y1,x0:x1])/robust_sd(y[y0:y1,x0:x1]) for x,y in zip(h,s)]))
    return d


def acquire(work):
    seq=sorted((ROOT/'data/左心室').glob('*4D_CBCT_Heart_10s'))
    rawfiles=[sorted(s.glob('*.dcm')) for s in seq]
    if len(seq)!=2 or any(len(fs)<600 for fs in rawfiles):
        raise ValueError('Expected the two original DICOM acquisitions')
    late=np.lib.format.open_memmap(work/'late_log.npy','w+',dtype='f4',shape=(600,474,648))
    early=np.lib.format.open_memmap(work/'early_log.npy','w+',dtype='f4',shape=late.shape)
    minimum=[65535,65535]; angle_gaps=[]; current=[]
    with tf.TiffFile(SOURCE/'proj_quality_check.tif') as t, tf.TiffFile(next(SOURCE.glob('Result*.tif'))) as sub:
        for k in range(600):
            e,l=[pydicom.dcmread(str(fs[k])) for fs in rawfiles]
            re=e.pixel_array[:,::-1];rl=l.pixel_array[:,::-1]
            if int(e.InstanceNumber)!=k+1 or int(l.InstanceNumber)!=k+1:
                raise ValueError(f'Instance order mismatch at {k}')
            if not np.array_equal(rl,t.pages[k].asarray()) or not np.array_equal(re.astype('i4')-rl.astype('i4'),sub.pages[k].asarray()[:,::-1]):
                raise ValueError(f'Raw projection mismatch at {k}')
            for raw,buf,i in ((re,early,0),(rl,late,1)):
                minimum[i]=min(minimum[i],int(raw.min()))
                buf[k]=-np.log(np.maximum(raw.astype('f4')-165,1)/65535.)
            ors=[np.arctan2(float(v.ImageOrientationPatient[1]),float(v.ImageOrientationPatient[0])) for v in (e,l)]
            angle_gaps.append(abs(np.rad2deg(np.angle(np.exp(1j*(ors[0]-ors[1]))))))
            current.append([float(e.XRayTubeCurrent)*float(e.ExposureTime),float(l.XRayTubeCurrent)*float(l.ExposureTime)])
    early.flush();late.flush()
    result={'matched_original_dicom_and_subtraction_frames':600,'common_log_pedestal':165,'raw_minima':minimum,
            'max_nominal_direction_difference_deg':float(max(angle_gaps)),'median_mAs':(np.median(current,axis=0)/1000).tolist()}
    if min(minimum)<=165:
        raise ValueError('Common pedestal crosses observed data')
    ref=tf.memmap(SOURCE/'recon_quality_check_heart_fov137p14_right20pct.tif')
    sign=np.where(np.arange(600)%2==0,1.,-1.).astype('f4')[:,None,None]
    for name,raw in [('early',early),('late',late)]:
        vol=reconstruct(raw)
        if name=='late':
            result['late_reference_rmse']=float(np.sqrt(np.mean((vol-ref)**2,dtype=np.float64)))
        np.save(work/(name+'_full.npy'),vol)
        slab=vol[22:29]
        half=reconstruct(raw*sign)[22:29]
        np.save(work/(name+'_halfdiff.npy'),half)
        result[name]={**metrics(slab),**split_diagnostic(slab,half)}
        print(name,result[name],flush=True)
    nominal=reconstruct(late,np.deg2rad(.5*np.arange(600)).astype('f4'))[22:29]
    np.save(work/'nominal_angle.npy',nominal)
    result['nominal_angle_late']=metrics(nominal)
    (work/'acquisitions.json').write_text(json.dumps(result,indent=2),encoding='utf8')


def local_projection_templates(work):
    early=np.load(work/'early_full.npy',mmap_mode='r')
    late=np.load(work/'late_full.npy',mmap_mode='r')
    contrast=nd.gaussian_filter(late-early,(1.,1.6,1.6))
    yy,xx=np.ogrid[:256,:256]
    template=np.zeros_like(contrast)
    for z in range(3,53):
        mask=(contrast[z]>.0035)&(((yy-136)/51)**2+((xx-165)/48)**2<1)
        labels,_=nd.label(mask)
        near=((yy-136)/16)**2+((xx-165)/14)**2<1
        ids=labels[near & mask]
        if not ids.size:continue
        pool=labels==np.bincount(ids).argmax()
        taper=.5-.5*np.cos(np.pi*np.clip(min(z-3,52-z)/10.,0,1))
        template[z]=nd.gaussian_filter(np.clip(contrast[z],0,.018)*pool,1.2)*taper
    centers=np.rint(detector_centres(SOURCE,[25,136,165])).astype(int)
    earlyp=np.load(work/'early_log.npy',mmap_mode='r')
    latep=np.load(work/'late_log.npy',mmap_mode='r')
    patches=[]; bases=[]
    # Keep the detector crop large enough to apply the correction smoothly outside the fit region.
    for inds in np.array_split(np.arange(600),12):
        geo,angles=geometry(SOURCE,inds)
        predicted=tigre.Ax(template,geo,angles)
        for j,k in enumerate(inds):
            y,x=centers[k];s=np.s_[y-54:y+55,x-67:x+68]
            bases.append(predicted[j][s])
            patches.append(latep[k][s]-earlyp[k][s])
    np.save(work/'template.npy',np.asarray(bases))
    np.save(work/'paired_patches.npy',np.asarray(patches))
    np.save(work/'centers.npy',centers)


def temporal_test(work,width,write_maps=True):
    basis=np.load(work/'template.npy')
    paired=np.load(work/'paired_patches.npy')
    centers=np.load(work/'centers.npy')
    original=np.load(work/'late_full.npy',mmap_mode='r')[22:29]
    h,w=paired.shape[1:];y,x=np.mgrid[:h,:w];y-=h//2;x-=w//2
    # Detrend with the opposite interleave only. Predict each frame's dynamic coefficients from its neighbours.
    smooth=nd.gaussian_filter(paired,(0,1.3,1.3))
    trend=np.empty_like(paired)
    for parity in (0,1):
        source=np.arange(1-parity,len(paired),2)
        sm=nd.gaussian_filter1d(smooth[source],width/2,axis=0,mode='nearest')
        all_idx=np.arange(parity,len(paired),2)
        for k in all_idx:
            i=np.clip((k-source[0])/2,0,len(source)-1)
            lo=int(i);hi=min(lo+1,len(source)-1)
            trend[k]=sm[lo]*(1-(i-lo))+sm[hi]*(i-lo)
    resid=smooth-trend
    drow,dcol=np.gradient(basis,axis=(1,2))
    # On the detector the target spans beyond individual 2-D pixels, so use a spatial holdout of tiled blocks.
    tile=((x//5+y//5)%2)==0
    selection=(np.abs(y)<=22)&(np.abs(x)<=52)
    fits=np.empty((2,600,3))
    data=[]
    for k in range(600):
        cols=np.stack([basis[k],-dcol[k],-drow[k]],-1)
        for j,m in enumerate([tile,~tile]):
            ids=selection&m
            design=np.column_stack([cols[ids],np.ones(ids.sum()),x[ids]/50,y[ids]/22])
            obs=resid[k][ids]
            coeff=np.linalg.lstsq(design,obs,rcond=None)[0]
            for _ in range(2):
                gap=obs-design@coeff
                scale=max(robust_sd(gap),.003)
                weight=np.sqrt(np.minimum(1,1.5*scale/np.maximum(np.abs(gap),1e-6)))
                coeff=np.linalg.lstsq(design*weight[:,None],obs*weight,rcond=None)[0]
            fits[j,k]=coeff[:3]
    def crossfit(curve):
        pred=np.empty_like(curve)
        for parity in (0,1):
            src=np.arange(1-parity,len(curve),2);dst=np.arange(parity,len(curve),2)
            for j in range(3):
                filt=nd.gaussian_filter1d(curve[src,j],.85,mode='nearest')
                pred[dst,j]=np.interp(dst,src,filt)
        return pred
    estimates=np.asarray([crossfit(f) for f in fits])
    limits=np.array([.7,12,12])
    clip_frac=np.mean(abs(estimates)>limits,axis=(0,1)).tolist()
    estimates=np.clip(estimates,-limits,limits)
    losses=np.zeros((4,600))
    for k in range(600):
        parts=np.stack([basis[k],-dcol[k],-drow[k]],-1)
        for j,mask in enumerate([~tile,tile]):
            ids=selection&mask
            obs=resid[k][ids]
            designs=parts[ids]*estimates[j,k]
            nuisance=np.column_stack([np.ones(ids.sum()),x[ids],y[ids]])
            residuals=np.column_stack([obs,obs-designs[:,0],obs-designs[:,1:].sum(axis=1),obs-designs.sum(axis=1)])
            # The same plane-removal operator is applied to each prediction and observation.
            residuals-=nuisance@np.linalg.lstsq(nuisance,residuals,rcond=None)[0]
            losses[:,k]+=np.sum(residuals**2,axis=0)
    curves=np.mean(estimates,axis=0)
    output={'trend_width_views':width,'clipped_fraction_gain_du_dv':clip_frac,
            'temporal_projection_R2':dict(zip(['brightness','shift','both'],
                    (1-losses[1:,5:-5].sum(axis=1)/losses[0,5:-5].sum()).tolist())),
            'coefficients_p10_p90':np.percentile(curves,[10,90],axis=0).tolist()}
    if write_maps:
        changes=[]
        taper=np.clip((67-np.abs(x))/10,0,1)*np.clip((54-np.abs(y))/10,0,1)
        for mode in ('brightness','shift'):
            proj=np.zeros((600,474,648),np.float32)
            for k,(v,u) in enumerate(centers):
                amp,du,dv=curves[k]
                patch=basis[k]*amp if mode=='brightness' else -dcol[k]*du-drow[k]*dv
                proj[k,v-54:v+55,u-67:u+68]=patch*taper
            change=reconstruct(proj)[22:29]
            np.save(work/('effect_'+mode+'.npy'),change)
            changes.append(change);output['after_'+mode]=metrics(original-change)
            del proj
        output['after_both']=metrics(original-changes[0]-changes[1])
        np.savetxt(work/'temporal_coefficients.csv',np.column_stack([np.arange(600),curves]),
                   delimiter=',',header='frame0,relative_projected_amplitude,horizontal_detector_shift_px,vertical_detector_shift_px',comments='')
    return output


def ray_exchange(work):
    """Replace a tracked ray bundle with measured earlier-run data; keep all other late-run rays."""
    early=np.load(work/'early_log.npy',mmap_mode='r')
    late=np.load(work/'late_log.npy',mmap_mode='r')
    base=np.load(work/'late_full.npy',mmap_mode='r')[22:29]
    half=np.load(work/'late_halfdiff.npy')
    y,x=np.mgrid[-40:41,-40:41]
    rr=np.hypot(y,x)
    mask=(.5-.5*np.cos(np.pi*np.clip((40-rr)/8,0,1))).astype('f4')
    result={}
    for name,point in [('target',[25,136,165]),('control',[25,100,77])]:
        centers=np.rint(detector_centres(SOURCE,point)).astype(int)
        patches=np.array([late[k,v-40:v+41,u-40:u+41]-early[k,v-40:v+41,u-40:u+41]
                          for k,(v,u) in enumerate(centers)])
        signal=nd.gaussian_filter(patches,(0,1.3,1.3))
        fast=np.empty_like(patches)
        for parity in (0,1):
            src=np.arange(1-parity,600,2)
            short=nd.gaussian_filter1d(signal[src],.80,axis=0,mode='nearest')
            slow=nd.gaussian_filter1d(signal[src],12,axis=0,mode='nearest')
            residual=short-slow
            for k in range(parity,600,2):
                pos=np.clip((k-src[0])/2,0,len(src)-1)
                lo=int(pos);hi=min(lo+1,len(src)-1)
                fast[k]=residual[lo]*(1-(pos-lo))+residual[hi]*(pos-lo)
        tests=[('all',patches),('fast',fast)]
        if name=='target':
            # Mis-timed local residual, preserving its amplitude distribution in 20-degree blocks.
            shuffled=np.roll(fast.reshape(15,40,81,81),15,axis=1).reshape(fast.shape)
            tests.append(('mistimed',shuffled))
        for mode,change in tests:
            proj=np.zeros_like(late,subok=False)
            for k,(v,u) in enumerate(centers):
                proj[k,v-40:v+41,u-40:u+41]=change[k]*mask
            effect=reconstruct(proj)[22:29].copy()
            corrected=base-effect
            stats=metrics(corrected)
            if mode=='all':
                proj[1::2]*=-1
                hd=half-reconstruct(proj)[22:29]
                stats.update(split_diagnostic(corrected,hd))
            np.save(work/f'exchange_{name}_{mode}.npy',corrected)
            result[name+'_'+mode]=stats
            print('exchange',name,mode,stats['radial_B'],flush=True)
            del proj
    return result


def noise_sensitivity(work):
    """Propagate independent detector noise through the measured late-run transmission and FDK."""
    model_file=ROOT/'outputs/round1_noise_matched/Control_2_7556/Heart_with_contrast_back/run.json'
    model=json.loads(model_file.read_text('utf8'))
    params=[np.array(model[k]) for k in ('knots_adu','fitted_mixed_difference_sigmas','fitted_row_lag1','fitted_column_lag1')]
    centers=np.rint(detector_centres(SOURCE,[25,148,216])).astype(int)
    yy,xx=np.ogrid[-12:13,-12:13]
    inside=yy**2+xx**2<=12**2
    signal=[];floor=[]; trials=[]
    base=np.load(work/'late_full.npy',mmap_mode='r')[22:29]
    with tf.TiffFile(SOURCE/'proj_quality_check.tif') as stack:
        for k,(v,u) in enumerate(centers):
            patch=stack.pages[k].asarray()[v-12:v+13,u-12:u+13][inside]
            signal.append(float(np.median(patch)-model['log_pedestal']))
            floor.append(int(np.count_nonzero(patch<=model['log_pedestal']+1)))
        low=np.argsort(signal)[:150]
        for seed in [20261208,20261209]:
            p=np.empty((600,474,648),dtype='f4')
            for k,page in enumerate(stack.pages):
                mean=nd.gaussian_filter(page.asarray().astype('f4'),1)
                sample=make_noisy(mean,*params,seed,k,model['log_pedestal'],model['real_raw_max'])
                p[k]=-np.log(np.maximum(sample.astype('f4')-model['log_pedestal'],1)/np.maximum(mean-model['log_pedestal'],1))
            full=reconstruct(p)[22:29].copy()
            p[low]=0
            higher=reconstruct(p)[22:29].copy()
            del p
            groups={}
            for mode in ('fine','radial'):
                def roi(im):
                    y0,y1,x0,x1=REGIONS['B']
                    values=band(im,mode)[:,y0:y1,x0:x1]
                    return values-values.mean((1,2),keepdims=True)
                whole,measured=roi(full),roi(base)
                part,remainder=roi(full-higher),roi(higher)
                groups[mode+'_noise_MAD_over_observed_MAD']=float(np.median([robust_sd(x)/robust_sd(y) for x,y in zip(whole,measured)]))
                lo_power,hi_power=np.mean(part**2),np.mean(remainder**2)
                groups[mode+'_low_quartile_energy_share']=float(lo_power/(lo_power+hi_power))
            trials.append(groups)
            print('noise trial',seed,groups,flush=True)
    return dict(noise_model=str(model_file),seeds=[20261208,20261209],runs=trials,b_rays_pedestal_subtracted_adu_p0_p25_p50_p100=np.percentile(signal,[0,25,50,100]).tolist(),
                b_ray_pixels_at_log_floor=sum(floor),b_ray_pixels_examined=int(inside.sum())*600,low_group_views=150)


def phase_repeatability(work):
    """Look for a repeatable fitted component over the four high-confidence image-derived cycles."""
    f=SOURCE/'cardiac_cycles_projection_review/cycles.csv'
    with f.open(encoding='utf-8-sig') as stream:
        cycles=[r for r in csv.DictReader(stream) if r['confidence']=='high']
    coefficients=np.loadtxt(work/'temporal_coefficients.csv',delimiter=',',skiprows=1)[:,1:]
    grid=np.arange(32)/32
    blocks=[]
    for row in cycles:
        start,peak,end=[int(row[k]) for k in ('start_min_frame0','representative_max_frame0','next_min_frame0')]
        frames=np.interp(grid,[0,.5,1],[start,peak,end])
        blocks.append([np.interp(frames,np.arange(len(c)),c) for c in coefficients.T])
    data=np.array(blocks)
    data-=data.mean(axis=2,keepdims=True)
    def correlations(blocks):
        return np.array([[np.corrcoef(v,w)[0,1] for v,w in zip(obs,(blocks.sum(axis=0)-obs)/(len(blocks)-1))] for obs in blocks])
    observed=correlations(data)
    rng=np.random.default_rng(4924)
    null=[]
    for _ in range(1000):
        rotated=np.array([np.roll(block,shift,axis=1) for block,shift in zip(data,rng.integers(0,32,len(data)))])
        null.append(np.median(correlations(rotated),axis=0))
    return dict(cycle_ids=[r['cycle_id'] for r in cycles],columns=['projected_amplitude','projected_horizontal_shift','projected_vertical_shift'],
                per_heldout_cycle_correlation=observed.tolist(),median_correlation=np.median(observed,axis=0).tolist(),
                random_phase_reference_p05_p95=np.percentile(null,[5,95],axis=0).tolist(),
                method='32 common phase samples, piecewise min/peak/next min, per-cycle mean removed. Reference rotates each cycle as a unit; descriptive, no ECG.')


def static_control(work):
    basis=np.load(work/'template.npy',mmap_mode='r')
    centers=np.load(work/'centers.npy')
    p=np.zeros((600,474,648),np.float32)
    yy,xx=np.mgrid[-54:55,-67:68]
    taper=np.clip((67-np.abs(xx))/10,0,1)*np.clip((54-np.abs(yy))/10,0,1)
    for k,(v,u) in enumerate(centers):
        p[k,v-54:v+55,u-67:u+68]=basis[k]*taper
    effect=reconstruct(p)[22:29].copy()
    early=np.load(work/'early_full.npy',mmap_mode='r')[22:29]
    late=np.load(work/'late_full.npy',mmap_mode='r')[22:29]
    yy,xx=np.ogrid[:256,:256]
    core=((xx-165)/14)**2+((yy-136)/12)**2<1
    surround=(((xx-165)/38)**2+((yy-136)/40)**2>1)&(((xx-165)/45)**2+((yy-136)/47)**2<1)
    def contrast(slab):
        return float(np.median(slab[3][core])-np.median(slab[3][surround]))
    response={'method':'Subtract static forward projection of local segmented enhancement estimated from the two volumes, single energy and local axial taper.',
              'late_minus_static_template':metrics(late-effect),'central_contrast_late':contrast(late),'central_contrast_after':contrast(late-effect),
              'central_contrast_early':contrast(early)}
    inputs=[early,late]+[np.load(work/('exchange_'+n+'.npy')) for n in ['target_fast','control_fast','target_mistimed']]
    y0,y1,x0,x1=REGIONS['B']
    angular={}
    for offset in [-20,-10,0,10,20]:
        vals=[]
        for slab in inputs:
            region=band(slab,'radial',offset)[:,y0:y1,x0:x1]
            vals.append(float(np.median([robust_sd(s) for s in region])))
        angular[str(offset)]=dict(zip(['early','late','target_fast','control_fast','target_mistimed'],vals))
    return dict(static_enhancement=response,directional_filter_offset_deg=angular)


def angle_steps():
    late=sorted((ROOT/'data/左心室').glob('*4D_CBCT_Heart_10s'))[-1]
    directions=[]
    for f in sorted(late.glob('*.dcm'))[:600]:
        item=pydicom.dcmread(str(f),specific_tags=['ImageOrientationPatient'],stop_before_pixels=True)
        u=item.ImageOrientationPatient
        directions.append(np.arctan2(float(u[1]),float(u[0])))
    effective=np.fromfile(SOURCE/'angles_h.raw',dtype='<f4').astype('f8')
    series={'source_dicom_orientation':np.unwrap(directions),'fdk_effective_geometry':effective}
    return {k:np.percentile(np.rad2deg(np.diff(v)),[0,50,100]).tolist() for k,v in series.items()}


def publish(work,output):
    from datetime import datetime
    from preview_b_motion import write_comparison

    early=np.load(work/'early_full.npy',mmap_mode='r')[22:29]
    late=np.load(work/'late_full.npy',mmap_mode='r')[22:29]
    fast=np.load(work/'exchange_target_fast.npy')
    records={k:json.loads((work/(k+'.json')).read_text('utf8')) for k in
             ('acquisitions','temporal_16','temporal_24','temporal_36','exchange','noise','static_and_direction')}
    headers=[pydicom.dcmread(str(sorted(p.glob('*.dcm'))[0]),stop_before_pixels=True)
             for p in sorted((ROOT/'data/左心室').glob('*4D_CBCT_Heart_10s'))]
    times=[str(h.AcquisitionTime) for h in headers]
    t0,t1=[datetime.strptime(t,'%H%M%S.%f') for t in times]
    records['acquisitions'].update(same_study_uid=headers[0].StudyInstanceUID==headers[1].StudyInstanceUID,
                                   acquisition_times=times,interval_seconds=(t1-t0).total_seconds(),
                                   angle_step_deg_min_median_max=angle_steps())
    y,x=np.ogrid[:256,:256]
    core=((x-165)/14)**2+((y-136)/12)**2<1
    annulus=(((x-165)/38)**2+((y-136)/40)**2>1)&(((x-165)/45)**2+((y-136)/47)**2<1)
    for key,img in [('early',early[3]),('late',late[3])]:
        records['acquisitions'][key]['core_minus_surrounding_median']=float(np.median(img[core])-np.median(img[annulus]))
    records['phase_repeatability']=phase_repeatability(work)
    records['metric_definition']=dict(real_tiff_page1=26,assessment_pages1=[23,29],regions_y0_y1_x0_x1_exclusive=REGIONS,
        radial_orientation_deg=float(np.rad2deg(np.arctan2(12,51))),long_axis_sigma_mm=2.6,short_axis_sigmas_mm=[.4,1.6],
        summary='median across seven slices of 1.4826 * median absolute deviation in ROI after directional difference of Gaussians; includes structure and noise.',
        ray_exchange='40 detector pixel radius and 8 pixel cosine taper. Target in zyx=25,136,165; spatial control=25,100,77. Blend in log projection space. Changed rays also cross other anatomy.',
        fast='Spatial Gaussian 1.3 px. Short minus slow component (1.6 and 24 full-view Gaussian sigmas), estimated on opposite interleave, interpolated onto held-out frame. Angles and acquisition time covary.',
        noise='Local measured intensity as the expected transmission, empirical signal-dependent detector model. Noise amplitudes are not attributable variance fractions.')
    names=['early','late','target_fast','control_fast','target_mistimed','target_all','control_all']
    slabs=[early,late]+[np.load(work/('exchange_'+k+'.npy')) for k in names[2:]]
    columns=[(title,slab[3],DX,(136,177),(144,207)) for title,slab in
             [('前一次 · 血池增强较弱',early),('后一次 · 血池明显增强',late),('后一次 · 扣除局部快速投影变化',fast)]]
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent,prefix='.b_real_') as temp:
        stage=Path(temp)/'result'
        stage.mkdir()
        write_comparison(stage/'real_streak_comparison.png','同一次检查，B 区的条纹为什么变强？',
                         '第 26 页，三图使用同一套 Hann FDK、空间坐标和灰度窗。上排视野 80 × 80 mm，灰度窗 0.009–0.039。',
                         columns,80,32,[(.009,.039),(.017,.030)],
                         '右列按采集顺序扣除两次扫描在增强区射线上的快速差异；B 区定向条纹幅度下降约 32%（相邻 7 层中位数）。')
        volume=np.stack(slabs)
        records['comparison_tiff']=dict(axis_order='TZYX',T=names,source_pages1=list(range(23,30)))
        dest=stage/'real_projection_comparisons.tif'
        tf.imwrite(dest,volume,imagej=True,resolution=(1/DX,1/DX),metadata={'axes':'TZYX','unit':'mm','spacing':.875})
        if not np.array_equal(tf.imread(dest),volume):
            raise ValueError('Published reconstruction stack differs from in-memory results')
        shutil.copyfile(work/'temporal_coefficients.csv',stage/'temporal_coefficients.csv')
        (stage/'results.json').write_text(json.dumps(records,indent=2,ensure_ascii=False),encoding='utf8')
        stage.rename(output)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUT)
    args=parser.parse_args()
    if args.output.exists():
        parser.error(f'Output already exists: {args.output}')
    with tempfile.TemporaryDirectory(prefix='real_b_streak_') as scratch:
        work=Path(scratch)
        acquire(work)
        local_projection_templates(work)
        for width in [16,24,36]:
            res=temporal_test(work,width,write_maps=width==24)
            (work/f'temporal_{width}.json').write_text(json.dumps(res,indent=2),encoding='utf8')
        for name,experiment in [('exchange',ray_exchange),('noise',noise_sensitivity),('static_and_direction',static_control)]:
            (work/(name+'.json')).write_text(json.dumps(experiment(work),indent=2),encoding='utf8')
        publish(work,args.output)


if __name__=='__main__':
    main()
