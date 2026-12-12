"""Paired FDK preview of measured local blood-pool boundary motion with optional detector noise."""
from __future__ import annotations

import argparse
import copy
import csv
import json
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
import scipy.ndimage as nd
import tifffile as tf

from simulate_real_projection_noise import (
    CASE, ROOT, SETTINGS, SOURCE, TigreTool, apply_reconstruction_calibration,
    calibrated_volume, load_series_calibration, load_series_settings, measured_geometry,
    nominal_geometry, reconstruct_prior, exposure_ratios, make_noisy,
    block_observations, summarize_blocks,
)
from utils.phase_mapping import load_cycle_markers

Z0, Z1 = 180, 250
Y0, Y1 = 90, 214
X0, X1 = 84, 194
Z_SHOW = 225
SHAPE = np.array([467, 256, 256])
SPACING = np.array([.375, .782*1.5*108/256, .782*1.5*108/256])
DEFAULT_OUTPUT = ROOT/'outputs/b_region_motion_preview/Control_2_7556'
ANGLE = np.linspace(0, 2*np.pi, 96, endpoint=False)


def segment(series):
    """Track the first lumen-to-tissue crossing along rays from an interior seed."""
    zz = np.arange(Z0, Z1)
    yc = np.interp(zz, [180, 200, 215, 225, 249], [166, 148, 142, 138, 132])
    xc = np.interp(zz, [180, 200, 215, 225, 249], [135, 138, 141, 142, 144])
    rad = np.arange(0, 58, .25)
    y, x = np.mgrid[Y0:Y1, X0:X1]
    masks, radii, raw_contrast = [], [], []
    for phase in range(1, 12):
        image = tf.memmap(series/f'phase_{phase:02d}_gt.tif')
        phase_radii, differences = [], []
        for k, z in enumerate(zz):
            arr = nd.gaussian_filter(image[z], .8)
            samples = nd.map_coordinates(arr, [yc[k]+np.sin(ANGLE[:,None])*rad,
                                                xc[k]+np.cos(ANGLE[:,None])*rad], order=1)
            blood = float(np.median(samples[:,:16]))
            # Ignore nearby enhanced branches when estimating the surrounding tissue.
            wall = float(np.median(samples[:,144:192][samples[:,144:192]<.029]))
            threshold = .5*(blood + wall)
            crossed = samples < threshold
            first = np.argmax(crossed, axis=1)
            valid = crossed.any(axis=1) & (first>4)
            ix = np.flatnonzero(valid)
            if len(ix)<len(ANGLE)*.75:
                raise ValueError(f'Insufficient visible lumen edge at phase {phase}, z {z}')
            left = samples[ix, first[ix]-1]
            right = samples[ix, first[ix]]
            rr = rad[first[ix]-1]+.25*(left-threshold)/np.maximum(left-right,1e-8)
            phase_radii.append(np.interp(ANGLE,ANGLE[ix],rr,period=2*np.pi))
            differences.append(blood-wall)
        rr = nd.gaussian_filter(np.asarray(phase_radii), (1.0,1.0),mode=('nearest','wrap'))
        signed = np.empty((len(zz),Y1-Y0,X1-X0),dtype=np.float32)
        for k in range(len(zz)):
            phi = np.arctan2(y-yc[k],x-xc[k])
            signed[k] = np.interp(phi,ANGLE,rr[k],period=2*np.pi)-np.hypot(y-yc[k],x-xc[k])
        masks.append(signed)
        radii.append(rr)
        raw_contrast.append(differences)
    return np.asarray(masks),np.asarray(radii),np.asarray(raw_contrast)


def filled(distance):
    return np.clip(.5+distance/2,0,1).astype(np.float32)


def temporal_positions(n):
    position = np.full(n,np.nan)
    for beat in load_cycle_markers(SETTINGS/'cycle.csv'):
        frames = np.arange(beat.start_index,min(beat.min_index,n))
        position[frames] = np.interp(frames,[beat.start_index,beat.max_index,beat.min_index],[0,10,0])
    if not np.isfinite(position).all():
        raise ValueError('Missing cardiac phase assignment')
    return np.rint(4*position).astype(int)


def select_geo(base, measured, indices):
    geo=copy.deepcopy(base)
    for key,values in measured.items():
        setattr(geo,key,values[indices].copy())
    return geo


def write_preview(output):
    from PIL import Image, ImageDraw, ImageFont
    from matplotlib.font_manager import findfont, FontProperties

    a=tf.memmap(output/'A_static.tif')[Z_SHOW]
    b=tf.memmap(output/'B_motion.tif')[Z_SHOW]
    real=tf.memmap(SOURCE/'recon_quality_check_heart_fov137p14_right20pct.tif')[25]
    page=Image.new('RGB',(819,868),'white')
    draw=ImageDraw.Draw(page)
    fontfile=findfont(FontProperties(family=['Microsoft YaHei','Noto Sans CJK SC','DejaVu Sans']))
    def caption(x,y,msg,sz,color='#26363e'):
        draw.text((x,y),msg,font=ImageFont.truetype(fontfile,sz),fill=color)
    caption(20,10,'血池边界运动能产生多远的条纹？',25)
    caption(20,49,'各图视野 80 × 80 mm。A、B 与真实参考共用灰度窗 0.009–0.039。',16)
    panels=[
        (a,138,146,SPACING[2],20,84,'A　固定血池 · 模拟第 226 页'),
        (b,138,146,SPACING[2],417,84,'B　运动血池 · 同一层面'),
        (b-a,138,146,SPACING[2],20,463,'B − A　运动引起的差异（放大显示）'),
        (real,136,169,120*.8/.7/256,417,463,'真实参考 · 第 26 页'),
    ]
    for i,(plane,cy,cx,dx,left,top,title) in enumerate(panels):
        size=342
        caption(left,top,title,17)
        shift=((np.arange(size)+.5)/size-.5)*80/dx
        yy,xx=np.meshgrid(cy+shift,cx+shift,indexing='ij')
        values=nd.map_coordinates(plane,[yy,xx],order=1)
        if i==2:
            g=np.clip(values/.0015,-1,1)
            white=np.array([249,248,242])
            colors=np.where(g[...,None]<0,np.array([37,99,155]),np.array([181,69,30]))
            rgb=(1-abs(g[...,None]))*white+abs(g[...,None])*colors
            image=Image.fromarray(rgb.astype('uint8'))
        else:
            image=Image.fromarray(np.uint8(np.clip((values-.009)/.030,0,1)*255))
        page.paste(image,(left,top+32))
    caption(20,838,'差值色标：蓝色 ≤ −0.0015，米白 = 0，橙色 ≥ +0.0015。两位个体按增强区选层。',14)
    page.save(output/'motion_preview.png')


def detector_logs(ideal, model):
    """Yield counterfactuals with identical exposure, ADC limits and log transform."""
    pedestal = model['log_pedestal']
    maximum = model['real_raw_max']
    incident = (maximum-pedestal)*exposure_ratios(SOURCE,len(ideal))
    params = [np.asarray(model[key]) for key in
              ('knots_adu','fitted_mixed_difference_sigmas','fitted_row_lag1','fitted_column_lag1')]
    for name in ('clean','noisy'):
        log = np.empty_like(ideal)
        blocks = []
        for i in range(len(ideal)):
            mean = (pedestal+incident[i]*np.exp(-ideal[i])).astype(np.float32)
            if name=='clean':
                raw = np.rint(np.clip(mean,pedestal+1,maximum)).astype(np.uint16)
            else:
                raw = make_noisy(mean,*params,model['seed'],i,pedestal,maximum)
            log[i] = -np.log(np.maximum(raw.astype(np.float32)-pedestal,1)/65535.)
            if i % 10 == 5:
                blocks.append(block_observations(raw))
        yield name, log, summarize_blocks(blocks).tolist()
        del log


def write_comparison(path, title, subtitle, columns, overview_mm, detail_mm, windows, footer):
    """Display native-resolution CT values at the same physical scale within each row."""
    from PIL import Image, ImageDraw, ImageFont
    from matplotlib.font_manager import findfont, FontProperties

    size=320; gap=16; left=20; top=100; bottom=474
    page=Image.new('RGB',(2*left+3*size+2*gap,840),'white')
    draw=ImageDraw.Draw(page)
    fontfile=findfont(FontProperties(family=['Microsoft YaHei','Noto Sans CJK SC','DejaVu Sans']))
    def label(x,y,s,pt,color='#26363e'):
        draw.text((x,y),s,font=ImageFont.truetype(fontfile,pt),fill=color)
    label(left,6,title,25);label(left,46,subtitle,15)
    for j,(heading,plane,dx,center,detail) in enumerate(columns):
        col=left+j*(size+gap)
        label(col,73,heading,16)
        for (cy,cx),mm,(lo,hi),y0 in zip([center,detail],[overview_mm,detail_mm],windows,[top,bottom]):
            shift=((np.arange(size)+.5)/size-.5)*mm/dx
            yy,xx=np.meshgrid(cy+shift,cx+shift,indexing='ij')
            gray=nd.map_coordinates(plane,[yy,xx],order=0,mode='nearest')
            page.paste(Image.fromarray((np.clip((gray-lo)/(hi-lo),0,1)*255).astype('uint8')),(col,y0))
        coord=np.array([col,top])+size*(.5+(np.array(detail[::-1])-np.array(center[::-1]))*dx/overview_mm)
        radius=.5*size*detail_mm/overview_mm
        draw.rectangle([tuple(coord-radius),tuple(coord+radius)],outline='#83c7c5',width=2)
    label(left,435,f'框内放大  ·  {detail_mm:g} × {detail_mm:g} mm，各列共用灰度窗 {windows[1][0]:.3f}–{windows[1][1]:.3f}',16)
    label(left,807,footer,14)
    page.save(path)


def write_noise_preview(output):
    columns=[]
    for label,stem in [('模拟 · 仅血池边界运动','B_motion'),('模拟 · 相同运动＋实测标定噪声','B_motion_noisy')]:
        columns.append((label,tf.memmap(output/(stem+'.tif'))[Z_SHOW],SPACING[2],(138,152),(146,179)))
    real=tf.memmap(SOURCE/'recon_quality_check_heart_fov137p14_right20pct.tif')[25]
    columns.append(('真实 · 同方向的血池外侧区域',real,120*.8/.7/256,(136,175),(144,201)))
    write_comparison(output/'noise_motion_comparison.png','加噪后，远离血池边缘的纹理有什么变化？',
                     '上排视野 80 × 80 mm，共用灰度窗 0.009–0.039。两幅模拟取同一切片，第 226 页。',columns,
                     80,32,[(.009,.039),(.014,.039)],'真实参考为第 26 页。两份数据来自不同个体；放大框按血池相对位置选取，显示保留原始像素。')
    info=json.loads((output/'parameters.json').read_text('utf8'))
    with Path(info['detector_noise_model']).with_name('noise_validation.csv').open(encoding='utf-8-sig') as f:
        ref=[float(r['highpass_mad_adu']) for r in csv.DictReader(f) if r['dataset']=='real_heldout']
    errors={name:(100*(np.asarray(info['detector_validation'][name])[:,1]/ref-1)).tolist()
            for name in ('A_static_noisy','B_motion_noisy')}
    # A small interior ROI measures visible grain at a comparable contrast location in each subject.
    def grain(slab,dy,cy,cx):
        y,x=np.ogrid[:slab.shape[1],:slab.shape[2]]
        inside=((x-cx)**2+(y-cy)**2)*dy**2<=4**2
        hp=slab-nd.gaussian_filter(slab,(0,1.5/dy,1.5/dy))
        return float(np.median([1.4826*np.median(abs(s[inside]-np.median(s[inside]))) for s in hp]))
    stats={}
    for name in info['detector_validation']:
        stats[name]=grain(tf.memmap(output/(name+'.tif'))[Z_SHOW-3:Z_SHOW+4],SPACING[2],138,142)
    stats['real']=grain(tf.memmap(SOURCE/'recon_quality_check_heart_fov137p14_right20pct.tif')[22:29],120*.8/.7/256,136,165)
    validation=dict(heldout_real_highpass_MAD_ADU=ref,simulated_percent_error_per_signal_bin=errors,
                    blood_core_highpass_MAD=stats,core_region='4 mm radius; robust MAD after 1.5 mm Gaussian background removal, median of 7 native planes. Different subjects.')
    (output/'noise_validation.json').write_text(json.dumps(validation,indent=2),encoding='utf8')


def run(output, noise_model=None):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    settings=load_series_settings(SETTINGS/'round1_heart_gt_settings.csv')[CASE]
    source=ROOT/'data/pig/AHFP-Round-1'/CASE
    angles, measured = measured_geometry(SOURCE,600)
    distances,radii,contrasts=segment(ROOT/'outputs/round1_contrast_gt_direct'/CASE)
    amplitude=float(np.median(contrasts[:,12:-12]))
    base=nominal_geometry(source,settings)
    image=nib.load(str(source/'IM00001_ct.nii.gz'))
    mu=calibrated_volume(np.asanyarray(image.dataobj),np.poly1d([1.,0.]),0,0,apply_air_threshold=False)
    fixed=TigreTool.project_tigre(mu,select_geo(base,measured,np.arange(600)),angles)
    del mu,image
    print('Computed 600 static thorax projections',flush=True)
    crop_shape=np.array(distances.shape[1:])
    local=TigreTool.build_tigre_geometry(crop_shape, SPACING,settings.n_detector,settings.d_detector_mm,
                                          settings.dso_mm,settings.dsd_mm)
    origin=np.array([Z0,Y0,X0])
    local.offOrigin=((origin+(crop_shape-1)/2-(SHAPE-1)/2)*SPACING).astype(np.float32)
    rows = np.arange(Z1-Z0)
    blend=.5-.5*np.cos(np.pi*np.clip(np.minimum(rows,len(rows)-1-rows)/12,0,1))
    mask0=filled(distances[0])
    pos=temporal_positions(len(angles))
    delta=np.zeros_like(fixed)
    for p in np.unique(pos):
        if p==0:
            continue
        lo,rem=divmod(int(p),4)
        signed=distances[lo]*(1-rem/4)+distances[min(lo+1,10)]*(rem/4)
        change=((filled(signed)-mask0)*blend[:,None,None]*amplitude).astype(np.float32)
        idx=np.flatnonzero(pos==p)
        delta[idx]=TigreTool.project_tigre(change,select_geo(local,measured,idx),angles[idx])
    print('Projected local boundary changes with fixed blood attenuation',flush=True)
    poly,*_=load_series_calibration(SETTINGS/'round1_heart_calibration.csv',CASE)
    with tempfile.TemporaryDirectory(dir=output.parent,prefix='.b_preview_') as folder:
        stage=Path(folder)/'publish'
        stage.mkdir()
        detector_validation = {}
        model = json.loads(noise_model.read_text('utf8')) if noise_model else None
        for group in ['A_static','B_motion']:
            if group=='B_motion':
                fixed+=delta
            variants = detector_logs(fixed, model) if model else [('',fixed,[])]
            for variant,proj,table in variants:
                name = group + ('_noisy' if variant=='noisy' else '')
                if table:
                    detector_validation[name] = table
                vol,spacing=reconstruct_prior(proj,base,angles,TigreTool(),
                    padding_row_pixels=settings.padding_row_pixels,padding_col_pixels=settings.padding_col_pixels,
                    fov_output_transverse_pixels=settings.fov_output_pixels,fov_source_pixels=settings.fov_source_pixels,
                    fov_mask_diameter_shrink_pixels=settings.fov_mask_shrink_pixels,measured_geometry=measured)
                if not np.allclose(spacing,SPACING) or tuple(vol.shape)!=tuple(SHAPE):
                    raise ValueError('Unexpected reconstruction grid')
                vol=apply_reconstruction_calibration(vol,poly)
                if not np.isfinite(vol).all():
                    raise ValueError('Nonfinite reconstructed intensity')
                path=stage/(name+'.tif')
                tf.imwrite(path,vol,imagej=True,resolution=(1/spacing[2],1/spacing[1]),
                           metadata={'axes':'ZYX','unit':'mm','spacing':spacing[0]})
                check=tf.memmap(path)
                if not np.array_equal(vol,check):
                    raise RuntimeError(path)
                del vol,check,proj
                print('Verified',name,flush=True)
        plane=Z_SHOW-Z0
        spread=np.ptp(radii[:,plane],axis=0)*SPACING[2]
        mask_file=ROOT/'outputs/round1_contrast_mask'/CASE
        overlaps={}
        for phase in [1,5]:
            labels=tf.memmap(mask_file/f'phase_{phase:02d}_mask.tif')[Z_SHOW,Y0:Y1,X0:X1]
            blood=distances[phase-1,plane]>0
            overlaps[str(phase)]={str(int(lab)):float(np.mean(labels[blood]==lab)) for lab in np.unique(labels)}
        a=tf.memmap(stage/'A_static.tif')
        b=tf.memmap(stage/'B_motion.tif')
        metrics={}
        from scipy.ndimage import distance_transform_edt
        for near,far in [(3,8),(8,13),(13,18)]:
            values=[]
            for z in range(Z_SHOW-3,Z_SHOW+4):
                footprint=np.zeros(a.shape[1:],bool)
                footprint[Y0:Y1,X0:X1]=np.max(distances[:,z-Z0],axis=0)>=0
                dist=distance_transform_edt(~footprint)*SPACING[2]
                yy,xx=np.indices(footprint.shape)
                sector=(dist>=near)&(dist<far)&(xx>142)&(np.abs(yy-138)<.6*(xx-142))
                vals=(b[z]-a[z])[sector]
                values.append(float(np.sqrt(np.mean(vals**2))))
            metrics[f'{near}-{far}mm']=float(np.median(values))
        info=dict(simulated_page1=Z_SHOW+1,real_page1=26,views=600,spacing_zyx_mm=SPACING.tolist(),
                  shape=SHAPE.tolist(),fixed_contrast_increment_per_mm=amplitude,source_phase_for_static=1,
                  source='CT-derived radial blood-to-tissue half-height crossings, not a manual lumen label',
                  phase_mask_label_fractions_in_lumen=overlaps,model='phase-1 thorax plus fixed-contrast moving lumen shell',
                  subphase_count=len(np.unique(pos)),cycle_schedule=str(SETTINGS/'cycle.csv'),
                  measured_scanner_geometry=True,filter='hann',dowang=False,added_noise=False,added_metal=False,
                  z_slab0=[Z0,Z1],end_taper_slices=12,phase_edge_excursion_mm_median=float(np.median(spread)),
                  phase_edge_excursion_mm_p90=float(np.percentile(spread,90)),right_sector_delta_rms=metrics)
        with (stage/'boundary_by_phase.csv').open('w',newline='',encoding='utf8') as f:
            w=csv.writer(f);w.writerow(['phase','angle_image_deg','edge_radius_mm'])
            for ph,rr in enumerate(radii[:,plane],1):
                w.writerows(zip([ph]*len(ANGLE),np.rad2deg(ANGLE),rr*SPACING[2]))
        if model:
            info.update(added_noise='paired clean and noisy variants', seed=model['seed'],
                        detector_noise_model=str(noise_model.resolve()), detector_validation=detector_validation,
                        validation_columns=['median_ADU','mixed_difference_MAD_ADU','lag1_row','lag1_column','patch_count'])
        (stage/'parameters.json').write_text(json.dumps(info,indent=2),encoding='utf8')
        del a,b
        write_preview(stage)
        if model:
            write_noise_preview(stage)
        stage.rename(output)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--detector-noise-model',type=Path)
    args=parser.parse_args()
    output = args.output or (ROOT/'outputs/b_region_motion_noise/Control_2_7556' if args.detector_noise_model else DEFAULT_OUTPUT)
    run(output,args.detector_noise_model)
