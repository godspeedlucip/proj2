"""Apply independently adjustable Poisson and Gaussian noise to cardiac projections."""
import argparse
import csv
import json
import tempfile
from pathlib import Path

import numpy as np
import scipy.ndimage as nd
from scipy.optimize import nnls
import tifffile as tf

from preview_b_motion import write_comparison
from preview_real_timed_heart import (
    MODEL, OUT as PREVIOUS, ROOT, SOURCE, SPACING, native_projections, calibrated_fdk,
)
from simulate_real_projection_noise import (
    CASE, EDGES, SETTINGS, exposure_ratios, block_observations, summarize_blocks,
    load_series_settings, make_projections, measured_geometry, nominal_geometry,
)

OUT=ROOT/'outputs/b_region_poisson_gaussian/Control_2_7556'


def real_reference(group):
    with MODEL.with_name('noise_validation.csv').open(encoding='utf-8-sig') as f:
        rows=[r for r in csv.DictReader(f) if r['dataset']==group]
    if [int(r['low_adu']) for r in rows]!=list(EDGES[:-1]):
        raise ValueError('Real detector statistics have unexpected bins')
    keys=['median_adu','highpass_mad_adu','row_lag1_proxy','column_lag1_proxy','patches']
    return np.array([[float(r[k]) for k in keys] for r in rows])


def digitize(raw,pedestal,maximum):
    return np.rint(np.clip(raw,pedestal+1,maximum)).astype('uint16')


def sample_raw(signal,gain,read_sd,pedestal,maximum,seed,view):
    if gain==0 and read_sd==0:
        return digitize(pedestal+signal,pedestal,maximum)
    rng=np.random.default_rng(np.random.SeedSequence([seed,view]))
    shot_signal=gain*rng.poisson(signal/gain) if gain else signal
    readout=rng.normal(0,read_sd,signal.shape) if read_sd else 0.
    return digitize(pedestal+shot_signal+readout,pedestal,maximum)


def fit_detector(ideal,incident,m):
    pedestal=m['log_pedestal']
    target=real_reference('real_fit')
    observations=[]
    for k in m['calibration_views']:
        raw=digitize(pedestal+incident[k]*np.exp(-ideal[k]),pedestal,m['real_raw_max'])
        observations.append(block_observations(raw))
    clean=summarize_blocks(observations)
    variance=target[:,1]**2
    noise_variance=np.maximum(variance-clean[:,1]**2,0)
    design=np.column_stack((target[:,0]-pedestal,np.ones(len(target))))
    # Compare relative errors across the six intensity bins instead of privileging the brightest.
    (gain,read_var),_=nnls(design/variance[:,None],noise_variance/variance)
    if gain<=0:
        raise ValueError('Real projections do not support a positive effective count gain')
    return float(gain),float(np.sqrt(read_var)),clean.tolist()


def projection_stacks(stage,ideal,incident,m,gain,read_sd):
    pedestal,maximum,seed=m['log_pedestal'],m['real_raw_max'],m['seed']
    valid=set(m['validation_views'])
    observations=[];floor=0;saturated=0
    names=['projection_clean_adu.tif','projection_pg_adu.tif']
    # Store every pre-log view for direct inspection. The first dimension is acquisition order.
    with tf.TiffWriter(stage/names[0],imagej=True) as clean_out, tf.TiffWriter(stage/names[1],imagej=True) as noisy_out:
        # tifffile writes a contiguous stack from a frame iterator. Replaying the clean
        # mapping costs less memory than holding a second 600-view stack.
        opts=dict(shape=ideal.shape,dtype='uint16',photometric='minisblack',metadata={'axes':'TYX'})
        clean_out.write((digitize(pedestal+incident[k]*np.exp(-p),pedestal,maximum)
                         for k,p in enumerate(ideal)),**opts)
        def noisy_frames():
            nonlocal floor,saturated
            for k,p in enumerate(ideal):
                raw=sample_raw(incident[k]*np.exp(-p),gain,read_sd,pedestal,maximum,seed,k)
                if k in valid: observations.append(block_observations(raw))
                floor+=np.count_nonzero(raw==pedestal+1)
                saturated+=np.count_nonzero(raw==maximum)
                yield raw
        noisy_out.write(noisy_frames(),**opts)
    return summarize_blocks(observations),float(floor/ideal.size),float(saturated/ideal.size)


def reconstruct_stored(path,pedestal,base,angles,measured,cfg):
    with tf.TiffFile(path) as stack:
        log=np.empty(stack.series[0].shape,'f4')
        if len(stack.pages)!=600 or log.shape!=(600,474,648) or stack.series[0].dtype!=np.uint16:
            raise ValueError(f'Unexpected raw stack {path}')
        for k,p in enumerate(stack.pages):
            log[k]=-np.log(np.maximum(p.asarray().astype('f4')-pedestal,1)/65535.)
    return calibrated_fdk(log,base,angles,measured,cfg)


def image_check(stage,noisy,reference_noisy,reference_clean):
    old=tf.memmap(reference_noisy)
    clean=tf.memmap(reference_clean)
    real=tf.memmap(SOURCE/'recon_quality_check_heart_fov137p14_right20pct.tif')
    dx=120*.8/.7/256
    columns=[('上一版 · 相关高斯',old[225],SPACING[1],(138,152),(146,179)),
             ('本次 · 独立泊松＋高斯',noisy[225],SPACING[1],(138,152),(146,179)),
             ('真实投影重建',real[25],dx,(136,175),(144,201))]
    write_comparison(stage/'noise_comparison.png','两种投影噪声经过同一套 FDK 后的纹理',
        '左、中列共用同一模拟运动序列，第 226 页。上排视野 80 × 80 mm，灰度窗 0.009–0.039。',columns,
        80,32,[(.009,.039),(.014,.039)],'右列取另一位个体的真实第 26 页。各列按相同物理尺度显示。')
    def texture(a,spacing,cy,cx):
        y,x=np.ogrid[:a.shape[1],:a.shape[2]]
        core=((x-cx)**2+(y-cy)**2)*spacing**2<=4**2
        hp=a-nd.gaussian_filter(a,(0,1.5/spacing,1.5/spacing))
        return float(np.median([1.4826*np.median(abs(v[core]-np.median(v[core]))) for v in hp]))
    return {k:texture(v[222:229],SPACING[1],138,142) for k,v in
            [('clean',clean),('previous',old),('poisson_gaussian',noisy)]} | {'real':texture(real[22:29],dx,136,165)}


def projection_preview(folder):
    from PIL import Image, ImageDraw, ImageFont
    from matplotlib.font_manager import FontProperties, findfont
    k=305
    y0,x0=474//2-64,648//2-64
    crops=[]
    for name in ('projection_clean_adu.tif','projection_pg_adu.tif'):
        with tf.TiffFile(folder/name) as stack:
            crops.append(stack.pages[k].asarray()[y0:y0+128,x0:x0+128].astype('f4'))
    diff=crops[1]-crops[0]
    low,high=np.percentile(crops[0],[2,98])
    limit=max(1,int(np.ceil(np.percentile(abs(diff),98))))
    tiles=[np.uint8(255*np.clip((c-low)/(high-low),0,1)) for c in crops]
    signed=np.clip(diff/limit,-1,1)[...,None]
    base=np.array([247,247,244])
    color=np.where(signed<0,np.array([39,92,151]),np.array([172,69,42]))
    tiles.append(np.uint8(base*(1-abs(signed))+color*abs(signed)))
    canvas=Image.new('RGB',(844,374),'white');pen=ImageDraw.Draw(canvas)
    face=findfont(FontProperties(family=['Microsoft YaHei','Noto Sans CJK SC','DejaVu Sans']))
    def label(x,y,t,size):
        pen.text((x,y),t,fill='#233844',font=ImageFont.truetype(face,size))
    label(12,4,'噪声加在探测器读数上',24)
    label(12,39,f'第 {k+1} 帧，探测器中央 128 × 128 像素。前两列共用灰度窗 {low:.0f}–{high:.0f} ADU。',15)
    for i,(name,tile) in enumerate(zip(['未加噪','泊松计数＋高斯读出','逐像素差值'],tiles)):
        x=12+278*i;label(x,66,name,16)
        canvas.paste(Image.fromarray(tile).resize((256,256),Image.Resampling.NEAREST),(x,91))
    label(12,350,f'差值以未加噪读数为基准。蓝色 ≤ −{limit} ADU，米白为 0，红色 ≥ +{limit} ADU。',14)
    canvas.save(folder/'projection_noise_example.png')


def execute(output,poisson_scale=1.,gaussian_scale=1.,motion_source='original'):
    if not all(np.isfinite(v) and v>=0 for v in (poisson_scale,gaussian_scale)):
        raise ValueError('Noise scales must be finite and nonnegative')
    if motion_source not in ('original','real-timed'):
        raise ValueError(f'Unknown motion source: {motion_source}')
    if output.exists(): raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.pg_',dir=output.parent) as temp:
        work=Path(temp)
        stage=work/'deliver';stage.mkdir()
        if motion_source=='original':
            cfg=load_series_settings(SETTINGS/'round1_heart_gt_settings.csv')[CASE]
            angles,measured=measured_geometry(SOURCE,cfg.n_projections)
            series=ROOT/'data/pig/AHFP-Round-1'/CASE
            base=nominal_geometry(series,cfg)
            make_projections(work/'ideal.npy',series,cfg,SETTINGS/'cycle.csv',angles,measured)
            ideal=np.load(work/'ideal.npy',mmap_mode='r')
            previous_folder=MODEL.parent
            reference_clean=previous_folder/'prior_clean_hann.tif'
            reference_noisy=previous_folder/'prior_noisy_hann.tif'
            old_stats=real_reference('sim_noisy_heldout')
        else:
            ideal,base,angles,measured,cfg,_,_=native_projections(work,work)
            if (work/'view_phases.csv').read_bytes()!=(PREVIOUS/'view_phases.csv').read_bytes():
                raise ValueError('View phases differ from the comparison reconstruction')
            previous_folder=PREVIOUS
            reference_clean=PREVIOUS/'heart_motion_clean.tif'
            reference_noisy=PREVIOUS/'heart_motion_noisy.tif'
            old_stats=np.array(json.loads((PREVIOUS/'parameters.json').read_text('utf8'))['detector_validation']['noisy'])
        m=json.loads(MODEL.read_text('utf8'))
        incident=(m['real_raw_max']-m['log_pedestal'])*exposure_ratios(SOURCE,len(ideal))
        baseline_gain,baseline_sd,clean_fit=fit_detector(ideal,incident,m)
        gain=baseline_gain*poisson_scale**2
        read_sd=baseline_sd*gaussian_scale
        print(f'Effective gain {gain:.6f} ADU/count, Gaussian SD {read_sd:.6f} ADU',flush=True)
        held,floor,ceiling=projection_stacks(stage,ideal,incident,m,gain,read_sd)
        del ideal
        clean,_=reconstruct_stored(stage/'projection_clean_adu.tif',m['log_pedestal'],base,angles,measured,cfg)
        previous=tf.memmap(reference_clean)
        rmse=float(np.sqrt(np.mean((clean-previous)**2,dtype=np.float64)))
        if rmse>1e-7: raise ValueError(f'Failed clean comparison: {rmse}')
        del previous,clean
        noisy,dx=reconstruct_stored(stage/'projection_pg_adu.tif',m['log_pedestal'],base,angles,measured,cfg)
        out=stage/'heart_motion_poisson_gaussian.tif'
        tf.imwrite(out,noisy,imagej=True,resolution=(1/dx[2],1/dx[1]),metadata={'axes':'ZYX','unit':'mm','spacing':dx[0]})
        if not np.array_equal(tf.memmap(out),noisy): raise ValueError('TIFF verification failed')
        reference=real_reference('real_heldout')
        result=dict(noise_model='Y=b+g*Poisson(S/g)+Normal(0,sigma_read^2); at g=0 replace g*Poisson(S/g) with S. Independent pixels and views before negative log.',
                    expected_signal='S=(maximum-b)*relative_mAs*exp(-p); effective count units',gain_adu_per_effective_count=gain,
                    read_noise_sd_adu=read_sd,seed=m['seed'],pedestal=m['log_pedestal'],maximum=m['real_raw_max'],
                    train_views=m['calibration_views'],heldout_views=m['validation_views'],signal_edges_adu=EDGES.tolist(),
                    fit='Nonnegative least squares for six relative high-pass variances after subtracting estimated noiseless anatomical background variance. Parameters depend on the chosen raw-image statistic.',
                    columns=['median_ADU','mixed_highpass_MAD_ADU','row_lag1_proxy','column_lag1_proxy','patch_count'],
                    clean_fit=clean_fit,real_heldout=reference.tolist(),previous_heldout=old_stats.tolist(),pg_heldout=held.tolist(),
                    pg_heldout_sigma_error_pct=(100*(held[:,1]/reference[:,1]-1)).tolist(),
                    previous_heldout_sigma_error_pct=(100*(old_stats[:,1]/reference[:,1]-1)).tolist(),
                    floor_fraction=floor,saturation_fraction=ceiling,clean_reconstruction_rmse_vs_previous=rmse,
                    poisson_scale=poisson_scale,gaussian_scale=gaussian_scale,baseline_gain_adu_per_count=baseline_gain,
                    baseline_read_noise_sd_adu=baseline_sd,motion_source=motion_source,
                    blood_core_highpass_MAD=image_check(stage,noisy,reference_noisy,reference_clean),motion_reference=str(previous_folder),log_divisor=65535)
        (stage/'parameters.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf8')
        projection_preview(stage)
        print('Held-out error percent:',result['pg_heldout_sigma_error_pct'],'core:',result['blood_core_highpass_MAD'],flush=True)
        stage.rename(output)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--poisson-scale',type=float,default=1.,help='Multiplier on the Poisson standard deviation (0 disables it)')
    parser.add_argument('--gaussian-scale',type=float,default=1.,help='Multiplier on the Gaussian readout standard deviation (0 disables it)')
    parser.add_argument('--motion-source',choices=('original','real-timed'),default='original',
                        help='Use original CT phases by default; real-timed reproduces the previous motion experiment')
    args=parser.parse_args()
    if not all(np.isfinite(v) and v>=0 for v in (args.poisson_scale,args.gaussian_scale)):
        parser.error('Noise scales must be finite and nonnegative')
    folder=f'{args.motion_source}_p{args.poisson_scale}_g{args.gaussian_scale}'
    execute(args.output or OUT/folder,args.poisson_scale,args.gaussian_scale,args.motion_source)
