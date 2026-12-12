"""Match two projection-noise models to a native UIH cardiac RAW reference."""
import argparse
import csv
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import tifffile as tf
from scipy.ndimage import gaussian_filter
from scipy.optimize import nnls
from PIL import Image, ImageDraw, ImageFont
from matplotlib.font_manager import findfont, FontProperties

import preview_poisson_gaussian as pg
from simulate_real_projection_noise import make_noisy

RAW=pg.SOURCE.parent/'联影-重建/prior_data_512X512X381-angle0-flipmode0-int16.raw'
BASE=pg.OUT/'original_p1.0_g1.0'
OUT=pg.ROOT/'outputs/uih_noise_match/Control_2_7556'
REFINED_OUT=OUT/'refined'
TRAIN=np.arange(0,600,10)
HOLD=np.arange(7,600,10)
SEED=20261207
REPEAT=20261218
CHECK=20261229
REAL_XY=120*.8/.7/256/1.1458963085
REAL_Z=.875/1.8656841152
SCALES=(0.,.45,.80)
WEIGHTS=np.r_[np.full(6,1/18),np.tile([.16,.11,1/3-.27],2)]
LABELS=['blood_fine','blood_mid','blood_coarse','tissue_fine','tissue_mid','tissue_coarse']


def raw_reference():
    if RAW.stat().st_size!=381*512*512*2:
        raise ValueError('Unexpected UIH RAW size')
    return np.memmap(RAW,dtype='<i2',mode='r',shape=(381,512,512))[:,:,::-1]


def mad(data):
    return 1.4826*np.median(abs(data-np.median(data)))


def region_locations(volume,real,split,offsets=None):
    dz,dx=(REAL_Z,REAL_XY) if real else (pg.SPACING[0],pg.SPACING[-1])
    if offsets is None:
        offsets=[-3.,-1.5,0.,1.5,3.] if split=='fit' else [-7.,-5.5,-4.,4.,5.5,7.]
    z,y,x=(118,156,222) if real else (225,138,142)
    zz=z+np.rint(np.array(offsets)/dz).astype(int)
    patches={'blood':[(zi,y,x) for zi in zz], 'tissue':[]}
    # Choose locally flat soft-tissue patches using low frequencies of the reference
    # or noise-free simulation, then use the same patches for every candidate.
    yy,xx=(range(136,206,8),range(181,253,8)) if real else (range(132,194,8),range(103,157,8))
    step=int(np.rint(3.25/dx))
    low,high,max_spread=(1040,1530,220) if real else (.0205,.029,.0033)
    for zi in zz:
        image=gaussian_filter(volume[zi].astype('f4'),1.2/dx)
        for cy in yy:
            for cx in xx:
                # Restrict the soft-tissue measurement to the visible cardiac wall
                # sectors rather than nearby chest tissue or another enhanced chamber.
                ellipse=((cy-y-1)/(50 if real else 47))**2+((cx-x+6)/(45 if real else 43))**2
                if ellipse>=1 or np.hypot(cy-y,cx-x)*dx<14.0:
                    continue
                if not (cx<=(205 if real else 124) or cy>=(191 if real else 174)):
                    continue
                patch=image[cy-step:cy+step+1,cx-step:cx+step+1]
                p10,p50,p90=np.percentile(patch,[10,50,90])
                if low<p50<high and p90-p10<max_spread:
                    patches['tissue'].append((int(zi),cy,cx))
    if len(patches['tissue'])<16:
        raise ValueError('Insufficient stable soft-tissue regions')
    return patches


def noise_metrics(volume,real,locations,contrast=None):
    dx=REAL_XY if real else pg.SPACING[-1]
    rr=int(np.ceil(10/dx)); yy,xx=np.ogrid[-rr:rr+1,-rr:rr+1]
    values=[]; medians=[]
    for name,spots in locations.items():
        radius=3.0 if name=='blood' else 3.25
        mask=(yy*yy+xx*xx)*dx*dx<=radius*radius
        scales=[];level=[]
        for z,y,x in spots:
            a=volume[z,y-rr:y+rr+1,x-rr:x+rr+1].astype('f4')
            level.append(np.median(a[mask]))
            row=[]
            for sigma in SCALES:
                im=gaussian_filter(a,sigma/dx) if sigma else a
                row.append(mad((im-gaussian_filter(im,1.5/dx))[mask]))
            scales.append(row)
        values.extend(np.median(scales,axis=0).tolist())
        medians.append(float(np.median(level)))
    normalization=contrast if contrast is not None else medians[0]-medians[1]
    if normalization<=0: raise ValueError('Expected enhanced blood to be brighter than soft tissue')
    return np.asarray(values)/normalization,medians


def preview(path,volumes,real,tones,chosen):
    face=findfont(FontProperties(family=['Microsoft YaHei','Noto Sans CJK SC','DejaVu Sans']))
    page=Image.new('RGB',(1048,678),'white')
    draw=ImageDraw.Draw(page)
    def label(x,y,s,p=16):
        draw.text((x,y),s,fill='#233844',font=ImageFont.truetype(face,p))
    label(18,8,'以联影 RAW 为参考的投影噪声对照',25)
    label(18,47,'上排为 62 mm 视野，下排为血池中心 16 mm 放大。各图以血池和软组织为灰度锚点。')
    views=[('联影 RAW · 第 119 层',real[118],REAL_XY,(156,222),tones['real']),
           ('相关高斯',volumes['correlated'][225],pg.SPACING[-1],(138,142),tones['sim']),
           ('泊松–高斯',volumes['pg'][225],pg.SPACING[-1],(138,142),tones['sim'])]
    from scipy.ndimage import map_coordinates
    for i,(title,image,dx,(cy,cx),tone) in enumerate(views):
        left=18+344*i; label(left,79,title,18)
        for side,top,size in [(62,108,308),(16,440,196)]:
            off=((np.arange(size)+.5)/size-.5)*side/dx
            y,x=np.meshgrid(cy+off,cx+off,indexing='ij')
            sample=map_coordinates(image,[y,x],order=0,output='f4')
            im=(sample-tone[1])/(tone[0]-tone[1])
            rendered=np.uint8(255*np.clip((im+.82)/2.20,0,1))
            page.paste(Image.fromarray(rendered),(left,top))
    a,b,*axis=chosen['correlated'];p,h=chosen['pg']
    c=axis[0] if axis else b
    label(18,647,f'相关高斯：幅度 {a:g}×，行相关 {b:g}×，列相关 {c:g}×。  泊松–高斯：泊松 {p:g}×，高斯 {h:g}×。')
    page.save(path)


def region_preview(path,raw,clean,locations,tones):
    from scipy.ndimage import map_coordinates
    face=findfont(FontProperties(family=['Microsoft YaHei','Noto Sans CJK SC','DejaVu Sans']))
    canvas=Image.new('RGB',(860,482),'white')
    pen=ImageDraw.Draw(canvas)
    for j,(v,z,cy,cx,dx,key,title) in enumerate([
        (raw,118,156,222,REAL_XY,'real','联影 RAW · 第 119 层'),
        (clean,225,138,142,pg.SPACING[-1],'sim','模拟干净重建 · 第 226 层'),
    ]):
        size=395;left=18+j*425;top=49;mm=62
        off=((np.arange(size)+.5)/size-.5)*mm/dx
        y,x=np.meshgrid(cy+off,cx+off,indexing='ij')
        pix=map_coordinates(v[z],[y,x],order=0,output='f4')
        blood,soft=tones[key]
        gray=np.uint8(255*np.clip(((pix-soft)/(blood-soft)+.82)/2.20,0,1))
        canvas.paste(Image.fromarray(gray),(left,top))
        pen.text((left,13),title,font=ImageFont.truetype(face,20),fill='#233844')
        for region,spots in locations[key]['fit'].items():
            color,r=('#5ed9f5',3.) if region=='blood' else ('#ffc569',3.25)
            for zi,yi,xi in spots:
                if zi!=z: continue
                x0=left+size*(.5+(xi-cx)*dx/mm)
                y0=top+size*(.5+(yi-cy)*dx/mm)
                d=size*r/mm
                pen.ellipse((x0-d,y0-d,x0+d,y0+d),outline=color,width=2)
    pen.text((18,454),'蓝圈为血池，黄圈为相邻心壁。示例层展示参与选参的位置。',font=ImageFont.truetype(face,16),fill='#233844')
    canvas.save(path)


def heart_projection_check(folder,indices=HOLD):
    from check_real_b_streaks import detector_centres
    from preview_real_timed_heart import simulated_centers
    cfg=pg.load_series_settings(pg.SETTINGS/'round1_heart_gt_settings.csv')[pg.CASE]
    angles,geom=pg.measured_geometry(pg.SOURCE,600)
    real_centers=detector_centres(pg.SOURCE,[25,136,165])
    sim_centers=simulated_centers(angles,geom,cfg)
    by,bx=np.meshgrid(33+7.5+16*np.arange(25),36+7.5+16*np.arange(36),indexing='ij')
    paths={'real':pg.SOURCE/'proj_quality_check.tif',
           'baseline_pg':BASE/'projection_pg_adu.tif',
           'pg':folder/'pg_projections_adu.tif','correlated':folder/'correlated_projections_adu.tif'}
    data={}
    for name,path in paths.items():
        patches=[]
        centers=real_centers if name=='real' else sim_centers
        with tf.TiffFile(path) as f:
            for i in indices:
                y,x=centers[i]
                select=(by-y)**2+(bx-x)**2<=75**2
                patches.append(pg.block_observations(f.pages[i].asarray())[select.ravel()])
        data[name]=np.concatenate(patches)
    table={}
    for lo,hi in zip(pg.EDGES[:-1],pg.EDGES[1:]):
        records={}
        for name,rows in data.items():
            candidates=rows[(rows[:,0]>=lo)&(rows[:,0]<hi)]
            if len(candidates)<48:
                continue
            flat=candidates[candidates[:,1]<=np.quantile(candidates[:,1],.25)]
            records[name]={'patches':int(len(flat)),'highpass_mad_adu':float(np.median(flat[:,2]))}
        if all(name in records for name in data):
            for name in ('baseline_pg','pg','correlated'):
                records[name]['relative_error_percent']=100*(records[name]['highpass_mad_adu']/records['real']['highpass_mad_adu']-1)
            table[f'{lo}-{hi}']=records
    return dict(method='Detector patches with centers within 75 pixels of the projected central blood pool. Low-spread quartile in each common intensity bin. Rays also cross neighboring anatomy.',
                reference_views=list(map(int,indices)),common_bins=table)


def run(ideal_path,output,refined=False):
    if output.exists(): raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    cfg=pg.load_series_settings(pg.SETTINGS/'round1_heart_gt_settings.csv')[pg.CASE]
    series=pg.ROOT/'data/pig/AHFP-Round-1'/pg.CASE
    base=pg.nominal_geometry(series,cfg)
    angles,geom=pg.measured_geometry(pg.SOURCE,600)
    ideal=np.load(ideal_path,mmap_mode='r')
    prior=json.loads(pg.MODEL.read_text('utf8'))
    pg_base=json.loads((BASE/'parameters.json').read_text('utf8'))
    b,mx=prior['log_pedestal'],prior['real_raw_max']
    incident=(mx-b)*pg.exposure_ratios(pg.SOURCE,600)
    signal=np.empty_like(ideal,subok=False)
    clean_raw=tf.memmap(BASE/'projection_clean_adu.tif')
    for k,frame in enumerate(ideal):
        signal[k]=incident[k]*np.exp(-frame)
        if not np.array_equal(pg.digitize(b+signal[k],b,mx),clean_raw[k]):
            raise ValueError(f'Clean original projection mismatch at frame {k}')
    del ideal,clean_raw
    raw=raw_reference()
    clean=tf.memmap(pg.MODEL.parent/'prior_clean_hann.tif')
    hold_indices=np.arange(3,600,10) if refined else HOLD
    offsets={'fit':[-6,-4,-2,0,2,4,6],'hold':[-10,-8,8,10]} if refined else {}
    locations={key:{split:region_locations(vol,key=='real',split,offsets.get(split)) for split in ('fit','hold')}
               for key,vol in [('real',raw),('sim',clean)]}
    fit_real,real_tone=noise_metrics(raw,True,locations['real']['fit'])
    _,sim_tone=noise_metrics(clean,False,locations['sim']['fit'])
    tone={'real':real_tone,'sim':sim_tone}
    del clean
    def texture(vol,key,split):
        norm=tone[key][0]-tone[key][1]
        return noise_metrics(vol,key=='real',locations[key][split],norm)[0]
    def detector_reference(indices):
        with tf.TiffFile(pg.SOURCE/'proj_quality_check.tif') as f:
            return pg.summarize_blocks([pg.block_observations(f.pages[i].asarray()) for i in indices])
    train_ref=detector_reference(TRAIN)
    target=np.r_[train_ref[:,1],fit_real]
    def score(vector,ref):
        return float(np.sqrt(np.dot(WEIGHTS,np.log(vector/ref)**2)))
    knots,sigmas,ry,rx=[np.asarray(prior[k]) for k in
        ('knots_adu','fitted_mixed_difference_sigmas','fitted_row_lag1','fitted_column_lag1')]
    g0,s0=pg_base['baseline_gain_adu_per_count'],pg_base['baseline_read_noise_sd_adu']
    log=np.empty_like(signal)
    history={}

    def measure(method,parameters,seed=SEED,stage=None,hold=False):
        a,c,*axis=parameters
        column=axis[0] if axis else c
        key=(method,*parameters,seed)
        if key in history and not hold: return history[key]
        wanted=set(TRAIN)|(set(hold_indices) if hold else set())
        dest=tf.memmap(stage/f'{method}_projections_adu.tif',shape=signal.shape,dtype='uint16',
                      imagej=True,photometric='minisblack',metadata={'axes':'TYX'}) if stage else None
        def frame(i):
            if method=='correlated':
                val=make_noisy(b+signal[i],knots,sigmas*a,ry*c,rx*column,seed,i,b,mx)
            else:
                val=pg.sample_raw(signal[i],g0*a*a,s0*c,b,mx,seed,i)
            if dest is not None: dest[i]=val
            log[i]=-np.log(np.maximum(val.astype('f4')-b,1)/65535.)
            obs=pg.block_observations(val) if i in wanted else None
            return obs,np.count_nonzero(val==b+1),np.count_nonzero(val==mx)
        with ThreadPoolExecutor(max_workers=6) as pool:
            frames=list(pool.map(frame,range(600)))
        if dest is not None: dest.flush()
        del dest
        vol,dx=pg.calibrated_fdk(log,base,angles,geom,cfg)
        fitted=pg.summarize_blocks([frames[i][0] for i in TRAIN])
        vec=np.r_[fitted[:,1],texture(vol,'sim','fit')]
        result=dict(method=method,multipliers=list(parameters),seed=seed,fit_score=score(vec,target),fit_metrics=vec.tolist(),
                    floor_fraction=sum(v[1] for v in frames)/signal.size,ceiling_fraction=sum(v[2] for v in frames)/signal.size)
        history[key]=result
        if hold:
            result['projection_hold']=pg.summarize_blocks([frames[i][0] for i in hold_indices]).tolist()
            result['texture_hold']=texture(vol,'sim','hold').tolist()
        if stage:
            path=stage/f'{method}_prior.tif'
            tf.imwrite(path,vol,imagej=True,resolution=(1/dx[2],1/dx[1]),metadata={'axes':'ZYX','spacing':dx[0],'unit':'mm'})
            if not np.array_equal(tf.memmap(path),vol): raise ValueError(f'Reconstruction TIFF verification failed: {path}')
        print(method,parameters,seed,round(result['fit_score'],5),flush=True)
        return result

    choices={}
    grids=[
        ('pg',[(1.,1.),(1.15,3.),(.85,3.5),(1.10,2.),(.95,2.8),(1.35,2.)]),
        ('correlated',[(1.,1.),(.75,1.),(1.30,1.),(1.0,.75),(1.0,1.20),(1.15,1.20)])]
    previous=dict(pg=(.95,2.8),correlated=(1.,1.,1.))
    if refined:
        grids=[
            ('pg',[(1.,1.),(.95,2.8),(.78,3.1),(.85,2.55),(1.05,2.15),(1.10,2.55),(1.22,1.6),(1.26,2.15)]),
            ('correlated',[(1.,1.,1.),(.92,1.,1.),(1.08,1.,1.),
                           (1.,.72,1.),(1.,1.28,1.),(1.,1.,.76),(1.,1.,1.24),
                           (.95,1.26,1.18),(1.05,.76,.82)])]
    for method,grid in grids:
        coarse=[measure(method,pair) for pair in grid]
        if method=='pg':
            design=np.array([[1,a*a,c*c] for a,c in grid])
            vals=np.array([r['fit_metrics'] for r in coarse])/target
            coeff=np.stack([nnls(design,q*q)[0] for q in vals.T])
            pp,hh=np.meshgrid(np.arange(.65,1.51,.05),np.arange(.4,4.51,.15))
            mat=np.column_stack([np.ones(pp.size),pp.ravel()**2,hh.ravel()**2])
            approx=np.sqrt(np.maximum(mat@coeff.T,1e-12))
            best=np.argmin(np.log(approx)**2@WEIGHTS)
            a,c=round(float(pp.ravel()[best]),2),round(float(hh.ravel()[best]),2)
            refine=[(a,c),(round(a+.09,2),max(0.,round(c-.28,2)))]
            if refined:
                refine.append((round(a-.07,2),round(c+.30,2)))
        elif refined:
            # Estimate a local three-parameter response around the existing
            # calibration. Verify the predicted minimum by running the exact FDK.
            points=np.asarray(grid)-1.
            features=lambda q: np.column_stack([np.ones(len(q)),q,q*q])
            matrix=features(points)
            amplitudes=np.log(np.asarray([r['fit_metrics'] for r in coarse])/target)
            coeff=np.linalg.lstsq(matrix,amplitudes,rcond=None)[0]
            yy=np.meshgrid(np.arange(.88,1.13,.02),np.arange(.72,1.30,.055),np.arange(.76,1.26,.045))
            trial=np.column_stack([q.ravel() for q in yy])
            estimate=np.square(features(trial-1.)@coeff)@WEIGHTS
            proposal=tuple(np.round(trial[np.argmin(estimate)],3))
            refine=[proposal,tuple(np.round((np.asarray(proposal)+1)/2,3)),
                    (round(proposal[0],3),round(proposal[1],3),1.)]
        else:
            a,c=min(coarse,key=lambda r:r['fit_score'])['multipliers']
            refine=[(round(a*.88,3),c),(round(a*1.12,3),c)]
        for pair in refine: measure(method,pair)
        top=sorted((r for r in history.values() if r['method']==method),key=lambda r:r['fit_score'])[:2]
        picks=list(dict.fromkeys([tuple(r['multipliers']) for r in top]+([previous[method]] if refined else [])))
        for pair in picks: measure(method,pair,REPEAT)
        choices[method]=min(picks,key=lambda pair:np.mean([history[(method,*pair,s)]['fit_score'] for s in (SEED,REPEAT)]))
    print('Parameters frozen:',choices,flush=True)
    hold_ref=detector_reference(hold_indices)
    ref_texture=texture(raw,'real','hold')
    with tempfile.TemporaryDirectory(dir=output.parent,prefix='.stage_') as temp:
        stage=Path(temp)/'published';stage.mkdir()
        results={}
        for method,selection in choices.items():
            chosen=measure(method,selection,stage=stage,hold=True)
            repeat=measure(method,selection,seed=CHECK,hold=True)
            baseline_params=previous[method] if refined else (1.,1.)
            baseline=chosen if selection==baseline_params else measure(method,baseline_params,hold=True)
            baseline_repeat=repeat if selection==baseline_params else measure(method,baseline_params,seed=CHECK,hold=True)
            for item in (chosen,repeat,baseline,baseline_repeat):
                detector=np.asarray(item['projection_hold'])
                item['projection_mape_pct']=float(np.mean(abs(detector[:,1]/hold_ref[:,1]-1))*100)
                item['texture_mape_pct']=float(np.mean(abs(np.asarray(item['texture_hold'])/ref_texture-1))*100)
                item['hold_score']=score(np.r_[detector[:,1],item['texture_hold']],np.r_[hold_ref[:,1],ref_texture])
            path=stage/f'{method}_projections_adu.tif'
            with tf.TiffFile(path) as f:
                if f.series[0].shape!=signal.shape or f.series[0].dtype!=np.uint16 or len(f.pages)!=600:
                    raise ValueError(f'Projection stack verification failed: {path}')
                sample=pg.summarize_blocks([pg.block_observations(f.pages[i].asarray()) for i in hold_indices])
                if not np.array_equal(sample,chosen['projection_hold']):
                    raise ValueError(f'Projection pixels changed on save: {path}')
            results[method]=dict(selected=chosen,repeat=repeat,baseline=baseline,baseline_repeat=baseline_repeat)
        with (stage/'parameter_search.csv').open('w',encoding='utf-8',newline='') as f:
            writer=csv.writer(f);writer.writerow(['method','multiplier_a','multiplier_b','multiplier_column','seed','fit_score'])
            for r in history.values():
                params=r['multipliers']
                writer.writerow([r['method'],*params,*([''] if len(params)==2 else []),r['seed'],r['fit_score']])
        with (stage/'regions.csv').open('w',encoding='utf-8',newline='') as f:
            writer=csv.writer(f);writer.writerow(['data','split','region','z0','y0','x0_as_displayed'])
            for key,splits in locations.items():
                for split,family in splits.items():
                    for region,pts in family.items():writer.writerows((key,split,region,*point) for point in pts)
        metrics=dict(reference=str(RAW),raw_shape_zyx=[381,512,512],raw_dtype='<i2',raw_display_reverses_x=True,
            estimated_real_spacing_zyx_mm=[REAL_Z,REAL_XY,REAL_XY],spacing_basis='Anatomical similarity to known-grid real FDK; RAW contains no header. Best constrained fit NCC 0.700; see estimated transform from real FDK indices.',
            estimated_transform_fdk_zyx_origin=[183.0438701,138.9354262,171.5367384],estimated_transform_fdk_zyx_center=[60,120,120],
            estimated_transform_fdk_z_scale=1.8656841152,estimated_transform_fdk_xy_scale=1.1458963085,
            estimated_transform_xy_rotation_rad=-.0150305682,estimated_transform_xy_shear_with_z=[.0628226348,.0338641758],
            scan_link='Identical neighboring 600-view PMatrix bytes, comparable cardiac enhancement anatomy, but standalone volume provenance is not embedded.',
            projection_reference=str(pg.SOURCE/'proj_quality_check.tif'),train=TRAIN.tolist(),hold=hold_indices.tolist(),offsets_mm=offsets,
            solid_region_radii_mm=[3.,3.25],reference_blood_and_tissue_anchors=tone,normalized_texture_labels=LABELS,
            preblur_sigmas_mm=SCALES,highpass_sigma_mm=1.5,hold_texture_ref=ref_texture.tolist(),
            fit_texture_ref=fit_real.tolist(),hold_projection_ref=hold_ref.tolist(),
            weights=WEIGHTS.tolist(),objective='Weighted log amplitude ratios; one third detector amplitude by intensity bin, two thirds RAW texture by region and scale.',
            pg_effective_gain=g0*choices['pg'][0]**2,pg_gaussian_sd_adu=s0*choices['pg'][1],
            pg_baseline_gain_adu_per_count=g0,pg_baseline_read_sd_adu=s0,
            correlated_knots_adu=knots.tolist(),correlated_mixed_diff_sigmas_adu=(sigmas*choices['correlated'][0]).tolist(),
            correlated_row_lag1=np.clip(ry*choices['correlated'][1],0,.70).tolist(),
            correlated_column_lag1=np.clip(rx*choices['correlated'][-1],0,.70).tolist(),
            cardiac_region_selection='Central enhanced blood pool and visually selected lateral/posterior cardiac wall sectors. Smoothed local intensity and spread gate the wall ROIs. No myocardial segmentation available for the vendor RAW.',
            correlated_noise_baseline=str(pg.MODEL),results=results,heart_projection_validation=heart_projection_check(stage,hold_indices))
        (stage/'results.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding='utf-8')
        render={k:tf.memmap(stage/f'{k}_prior.tif') for k in choices}
        preview(stage/'comparison.png',render,raw,tone,choices)
        region_preview(stage/'cardiac_regions.png',raw,tf.memmap(pg.MODEL.parent/'prior_clean_hann.tif'),locations,tone)
        del render
        stage.rename(output)
    print('Published',output,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--ideal',type=Path,help='Reuse existing original-phase line integrals')
    parser.add_argument('--refine',action='store_true',help='Refine separate row and column correlations and check new held-out slices')
    args=parser.parse_args()
    output=args.output or (REFINED_OUT if args.refine else OUT)
    if args.ideal:
        run(args.ideal,output,refined=args.refine)
    else:
        with tempfile.TemporaryDirectory(prefix='uih_noise_') as temp:
            ideal_path=Path(temp)/'ideal.npy'
            cfg=pg.load_series_settings(pg.SETTINGS/'round1_heart_gt_settings.csv')[pg.CASE]
            angles,geom=pg.measured_geometry(pg.SOURCE,600)
            pg.make_projections(ideal_path,pg.ROOT/'data/pig/AHFP-Round-1'/pg.CASE,cfg,pg.SETTINGS/'cycle.csv',angles,geom)
            run(ideal_path,output,refined=args.refine)
