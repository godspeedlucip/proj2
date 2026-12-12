"""Inspect the preserved DICOM detector pixels and the two matched synthetic stacks."""
import json
import tempfile
from pathlib import Path

import numpy as np
from pydicom import dcmread
from scipy.ndimage import gaussian_filter
import tifffile as tf

from check_real_b_streaks import detector_centres
from preview_real_timed_heart import simulated_centers
import tune_uih_noise as t

SOURCE=t.pg.SOURCE
INPUT=SOURCE/'cardiac_cycles_prior_fdk_preserved_headers/Prior/projections_dicom'
TARGET=t.REFINED_OUT/'projection_noise_diagnosis.json'
HOLD=np.arange(3,600,10)
CONFIG={
    'region_radius_px':75,
    'heart_bin_edges':[250,500,1000],
    'fine_sigmas_px':[0,1.25],
    'middle_sigmas_px':[.80,2.35],
    'large_sigmas_px':[1.5,4.25],
}
HEADER=('Modality','Manufacturer','ManufacturerModelName','BitsStored','Rows','Columns',
        'PhotometricInterpretation','ImagerPixelSpacing','PixelSpacing','DetectorBinning',
        'DetectorType','KVP','DistanceSourceToDetector','ExposureTime','XRayTubeCurrent')


def read_real(work):
    paths=sorted(INPUT.glob('*.dcm'))
    if [int(p.name.split('_',1)[0]) for p in paths]!=list(range(600)):
        raise ValueError('Unexpected DICOM view order')
    raw=np.lib.format.open_memmap(work/'detector.npy',mode='w+',dtype='uint16',shape=(600,474,648))
    exposures=[];values=[]
    with tf.TiffFile(SOURCE/'proj_quality_check.tif') as stack:
        for i,path in enumerate(paths):
            ds=dcmread(path)
            pixels=ds.pixel_array
            if not np.array_equal(pixels,stack.pages[i].asarray()):
                raise ValueError(f'TIFF differs from preserved DICOM at frame {i}')
            if i==0:
                tags={k:str(getattr(ds,k)) for k in HEADER if hasattr(ds,k)}
            raw[i]=pixels
            exposures.append(float(ds.ExposureTime)*float(ds.XRayTubeCurrent)/1000.)
            values.append(float(ds.KVP))
    return raw,tags,exposures,values


def block_metrics(stack,centers,angles):
    yy,xx=np.meshgrid(33+7.5+16*np.arange(25),36+7.5+16*np.arange(36),indexing='ij')
    retain=[]
    for i in HOLD:
        v,u=centers[i]
        area=((yy-v)**2+(xx-u)**2<=CONFIG['region_radius_px']**2).ravel()
        here=np.asarray(stack[i],dtype='f4')
        filtered=[gaussian_filter(here,s) if s else here
                  for s in (0,.8,1.25,1.5,2.35,4.25)]
        def blocks(image):
            return image[33:433,36:612].reshape(25,16,36,16).transpose(0,2,1,3)[...,2:-2,2:-2][area.reshape(25,36)]
        bands=[blocks(filtered[j]-filtered[k]) for j,k in ((0,2),(1,4),(3,5))]
        a2,b2=np.asarray(stack[i-2],dtype='f4'),np.asarray(stack[i+2],dtype='f4')
        weight=(angles[i]-angles[i-2])/(angles[i+2]-angles[i-2])
        residue=here-((1-weight)*a2+weight*b2)
        angular=[blocks((gaussian_filter(residue,n) if n else residue)-gaussian_filter(residue,m))
                 for n,m in ((0,1.25),(.8,2.35),(1.5,4.25))]
        transform=t.pg.block_observations(here)[area]
        amps=[1.4826*np.median(abs(a-np.median(a,axis=(1,2),keepdims=True)),axis=(1,2))
              for a in bands+angular]
        retain.append(np.column_stack([transform,*amps]))
    observations=np.concatenate(retain)
    out={}
    for lo,hi in zip(CONFIG['heart_bin_edges'][:-1],CONFIG['heart_bin_edges'][1:]):
        inside=observations[(observations[:,0]>=lo)&(observations[:,0]<hi)]
        if len(inside)<64:
            continue
        flat=inside[inside[:,1]<=np.quantile(inside[:,1],.25)]
        x=np.median(flat,axis=0)
        out[f'{lo}-{hi}']={'selected_patches':len(flat),'median_signal_adu':x[0],
                'raw_mixed_difference_mad_adu':x[2],'row_col_lag_proxy':x[3:5].tolist(),
                'spatial_band_mads_adu':x[5:8].tolist(),'angle_difference_band_mads_adu':x[8:11].tolist(),
                'raw_middle_to_fine':x[6]/x[5],'angle_difference_middle_to_fine':x[9]/x[8]}
    return out


def heart_transmission(stack,centers,pedestal):
    yy,xx=np.ogrid[:474,:648]
    by_view=[]; floors=0; ceiling=0; count=0
    for i,(y,x) in enumerate(centers):
        mask=(yy-y)**2+(xx-x)**2<=12.**2
        raw=stack[i][mask]
        by_view.append(np.percentile(raw.astype('f4')-pedestal,[5,50,95]))
        floors+=np.count_nonzero(raw<=pedestal+1)
        ceiling+=np.count_nonzero(raw>=51000)
        count+=raw.size
    vals=np.array(by_view)
    lowest=np.argsort(vals[:,1])[:150]
    return dict(view_median_p0_p25_p50_p75_p100=np.percentile(vals[:,1],[0,25,50,75,100]).tolist(),
                lowest_view_index=int(lowest[0]),lowest_quartile_views=lowest.tolist(),
                floor_pixels=int(floors),ceiling_pixels=int(ceiling),pixels=count)


def persistent_pattern(stack):
    # Cross-correlate independently accumulated detector residuals over widely
    # separated angular sectors. Persistent hardware patterns remain at fixed pixels.
    result=[]
    cohort=[range(20,290,3),range(310,580,3)]
    for views in cohort:
        accum=np.zeros((394,568),'f8'); counts=np.zeros_like(accum)
        for i in views:
            a=np.asarray(stack[i,37:433,36:606],dtype='f4')
            smooth=gaussian_filter(a,2.4)
            gy,gx=np.gradient(smooth)
            keep=(smooth>250)&(smooth<6000)&(np.hypot(gx,gy)/smooth<.012)
            # Remove low-order local anatomy, then normalize the detector residual.
            residue=np.diff(np.diff(a,axis=0,n=2),axis=1,n=2)[...]/(6*np.sqrt(np.maximum(smooth[1:-1,1:-1]-165,1)))
            ok=keep[1:-1,1:-1]
            accum+=np.clip(residue,-3,3)*ok
            counts+=ok
        result.append((accum/np.maximum(counts,1),counts))
    (a,n),(b,m)=result
    keep=(n>=12)&(m>=12)
    def axis_stats(axis):
        aa=np.sum(a*keep,axis=axis)/np.maximum(keep.sum(axis=axis),1)
        bb=np.sum(b*keep,axis=axis)/np.maximum(keep.sum(axis=axis),1)
        valid=keep.sum(axis=axis)>=35
        return float(np.corrcoef(aa[valid],bb[valid])[0,1])
    shifted=[]
    for dy,dx in [(0,1),(1,0),(0,4),(4,0),(0,12),(12,0)]:
        first=np.s_[12:-12,12:-12]
        second=np.s_[12+dy:a.shape[0]-12+dy,12+dx:a.shape[1]-12+dx]
        common=keep[first]&keep[second]
        shifted.append(dict(dv=dy,du=dx,correlation=float(np.corrcoef(a[first][common],b[second][common])[0,1])))
    return dict(shared_detector_pixels=int(np.count_nonzero(keep)),
                pixel_split_correlation=float(np.corrcoef(a[keep],b[keep])[0,1]),
                row_summary_split_correlation=axis_stats(1),column_summary_split_correlation=axis_stats(0),
                shifted_controls=shifted,
                middle_residual_rms_by_split=[float(np.sqrt(np.mean(s[keep]**2))) for s in (a,b)])


def paired_transmission(real,sim,real_centers,sim_centers,pedestal,angles):
    dy,dx=np.ogrid[:474,:648]
    sites=[(0,0),(0,-28),(0,28),(-28,0),(28,0)]
    summary={}
    for y,x in sites:
        values=[]
        for stack,centers in ((real,real_centers),(sim,sim_centers)):
            meds=[np.median(stack[i][(dy-cy-y)**2+(dx-cx-x)**2<=12**2])-pedestal for i,(cy,cx) in enumerate(centers)]
            values.append(np.asarray(meds))
        ratio=values[0]/np.maximum(values[1],1)
        key=f'{y},{x}'
        summary[key]={'net_adu_medians':list(map(float,np.median(values,axis=1))),
                      'real_to_sim_p10_p50_p90':np.percentile(ratio,[10,50,90]).tolist(),
                      'transmission_angle_correlation':float(np.corrcoef(*values)[0,1]),
                      'frames_where_real_transmission_is_higher':int(np.count_nonzero(ratio>1)),
                      'median_net_adu_by_view_sector':[[float(np.median(v[idx])) for idx in np.array_split(np.arange(len(angles)),6)] for v in values]}
    return dict(detector_patch_radius_px=12,sites_detector_offset_yx_px=summary,
                note='Matched offsets from geometric center and equal exposure metadata. The real and simulated hearts are different subjects.')


def run(work):
    cfg=t.pg.load_series_settings(t.pg.SETTINGS/'round1_heart_gt_settings.csv')[t.pg.CASE]
    angles,geometry=t.pg.measured_geometry(SOURCE,600)
    cent_real=detector_centres(SOURCE,[25,136,165])
    cent_sim=simulated_centers(angles,geometry,cfg)
    real,header,mAs,kv=read_real(work)
    raw_range=[int(real.min()),int(real.max())]
    out=dict(dicom_folder=str(INPUT),matched_tiff_frames=600,detector_tags=header,detector_raw_range=raw_range,
             kVp_values=sorted(set(kv)),mAs_percentiles=np.percentile(mAs,[0,25,50,75,100]).tolist(),
             settings=CONFIG,
             assessment='Descriptive residuals with mixed anatomical content. Angular differences remove fixed patterns but can retain motion and anatomy. Comparisons target signal bins common to heart ray bundles.',
             paired_transmission=paired_transmission(real,tf.memmap(t.BASE/'projection_clean_adu.tif'),cent_real,cent_sim,165,angles),
             measurements={})
    for name,stack,centers in [('real',real,cent_real),
        ('correlated',tf.memmap(t.REFINED_OUT/'correlated_projections_adu.tif'),cent_sim),
        ('pg',tf.memmap(t.REFINED_OUT/'pg_projections_adu.tif'),cent_sim)]:
        row=dict(heart_transmission=heart_transmission(stack,centers,165),
                 local_stats=block_metrics(stack,centers,angles),persistent_pattern=persistent_pattern(stack))
        out['measurements'][name]=row
        reduced={k:v for k,v in row['heart_transmission'].items() if k!='lowest_quartile_views'}
        print(name,reduced,row['local_stats'],row['persistent_pattern'],flush=True)
    temp=TARGET.with_suffix('.new')
    temp.write_text(json.dumps(out,indent=2,ensure_ascii=False),encoding='utf-8')
    temp.replace(TARGET)


if __name__=='__main__':
    with tempfile.TemporaryDirectory(prefix='uih_detector_diagnosis_') as folder:
        run(Path(folder))
