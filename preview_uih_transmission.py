"""Fit one effective two-exponential transmission model and reconstruct one cardiac noise example."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile

import numpy as np
from scipy.optimize import minimize_scalar
import tifffile as tf

from check_real_b_streaks import detector_centres
from diagnose_uih_projection_noise import INPUT, read_real
from preview_b_motion import write_comparison
from preview_real_timed_heart import simulated_centers
from simulate_real_projection_noise import make_noisy
import tune_uih_noise as uih

OUT=uih.OUT/'transmission_corrected'
HARD_ATTENUATION_RATIO=.70
QUANTILES=np.array([.1,.25,.50,.75,.90])
SITES=[(0,0),(0,-28),(0,28),(-28,0),(28,0)]
SITE_WEIGHTS=np.array([2.,1.,1.,1.,1.])/6
SEED=20261207


def site_values(ideal,real,sim_center,real_center,pedestal):
    yy,xx=np.ogrid[:474,:648]
    sim=np.empty((600,len(SITES)),dtype='f8')
    target=np.empty_like(sim)
    for i in range(len(ideal)):
        sy,sx=sim_center[i]
        ry,rx=real_center[i]
        for j,(v,h) in enumerate(SITES):
            sm=(yy-sy-v)**2+(xx-sx-h)**2<=12**2
            rm=(yy-ry-v)**2+(xx-rx-h)**2<=12**2
            sim[i,j]=np.median(ideal[i][sm])
            target[i,j]=np.median(real[i][rm])-pedestal
    if np.any(target<=0):
        raise ValueError('Expected positive cardiac transmission over the baseline')
    return sim,target


def transmission(p,weight):
    return (1-weight)*np.exp(-p)+weight*np.exp(-HARD_ATTENUATION_RATIO*p)


def fit_hard_fraction(p,target,incident,train):
    observed=np.quantile(target[train],QUANTILES,axis=0)
    def distribution_loss(weight):
        predicted=np.quantile(incident[train,None]*transmission(p[train],weight),QUANTILES,axis=0)
        return float(np.mean(np.square(np.log(predicted/observed))@SITE_WEIGHTS))
    result=minimize_scalar(distribution_loss,bounds=(0,.60),method='bounded',
                           options={'xatol':1e-6})
    if not result.success:
        raise RuntimeError(result.message)
    return float(result.x)


def held_transmission(p,observed,incident,weight,hold):
    previous=incident[:,None]*np.exp(-p)
    updated=incident[:,None]*transmission(p,weight)
    obs=np.quantile(observed[hold],QUANTILES,axis=0)
    old=np.quantile(previous[hold],QUANTILES,axis=0)
    new=np.quantile(updated[hold],QUANTILES,axis=0)
    def quality(q):
        return float(np.sqrt(np.mean(np.square(np.log(q/obs))@SITE_WEIGHTS)))
    # Separate unpaired distribution agreement from paired-by-angle agreement.
    reports={'rows':QUANTILES.tolist(),'site_offsets_detector_yx_px':SITES,
             'real_adu':obs.tolist(),'before_adu':old.tolist(),'after_adu':new.tolist(),
             'distribution_log_rmse_before':quality(old),'distribution_log_rmse_after':quality(new)}
    for name,value in (('before',previous),('after',updated)):
        reports['angle_paired_log_rmse_'+name]=float(np.sqrt(np.mean(
            np.square(np.log(value[hold]/observed[hold]))@SITE_WEIGHTS)))
    return reports


def save_volume(path,vol,dx):
    tf.imwrite(path,vol,imagej=True,resolution=(1/dx[2],1/dx[1]),
               metadata={'axes':'ZYX','spacing':dx[0],'unit':'mm'})
    if not np.array_equal(tf.memmap(path),vol):
        raise ValueError(f'Volume verification failed: {path}')


def image_metrics(stage,clean,corrected):
    raw=uih.raw_reference()
    old_clean=tf.memmap(uih.pg.MODEL.parent/'prior_clean_hann.tif')
    old=tf.memmap(uih.REFINED_OUT/'correlated_prior.tif')
    offsets=([-6,-4,-2,0,2,4,6],[-10,-8,8,10])
    spots={}
    for key,v,real in [('sim',old_clean,False),('real',raw,True)]:
        spots[key]=[uih.region_locations(v,real,'fit',o) for o in offsets]
    rows={}
    views=[]
    for key,volume,reference,tag,name in [
        ('real',raw,raw,'real','联影 RAW · 第 119 层'),
        ('before',old,old_clean,'sim','修正前 · 第 226 层'),
        ('after',corrected,clean,'sim','修正透射后 · 第 226 层'),
    ]:
        real=(tag=='real')
        _,tone=uih.noise_metrics(reference,real,spots[tag][0])
        contrast=tone[0]-tone[1]
        metric,_=uih.noise_metrics(volume,real,spots[tag][1],contrast)
        rows[key]={'held_texture':metric.tolist(),'blood_to_wall_contrast':contrast,'anchors':tone}
        z,cy,cx=(118,156,222) if real else (225,138,142)
        spacing=uih.REAL_XY if real else uih.pg.SPACING[-1]
        plane=(volume[z].astype('f4')-tone[1])/contrast
        views.append((name,plane,spacing,(cy,cx),(cy,cx)))
    ref=np.asarray(rows['real']['held_texture'])
    for k in ('before','after'):
        vec=np.asarray(rows[k]['held_texture'])
        rows[k]['texture_mape_pct']=float(np.mean(abs(vec/ref-1.))*100)
        rows[k]['blood_coarse_to_fine']=float(vec[2]/vec[0])
    rows['real']['blood_coarse_to_fine']=float(ref[2]/ref[0])
    write_comparison(stage/'comparison.png','修正透射强度前后的心脏重建',
        '各列用各自血池与心壁的灰度差归一化。上排视野 58 × 58 mm，粗细纹理可在下排对照。',views,
        58,24,[(-.65,1.65),(-.40,1.60)],
        '两幅模拟使用同一 CT 时相、相关高斯噪声模型、随机种子和 Hann FDK。')
    return rows


def run(ideal_path,output):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    p=uih.pg
    cfg=p.load_series_settings(p.SETTINGS/'round1_heart_gt_settings.csv')[p.CASE]
    base=p.nominal_geometry(p.ROOT/'data/pig/AHFP-Round-1'/p.CASE,cfg)
    angles,geom=p.measured_geometry(p.SOURCE,600)
    model=json.loads((uih.REFINED_OUT/'results.json').read_text('utf-8'))
    knots,sigmas,row,col=[np.array(model[name]) for name in
        ('correlated_knots_adu','correlated_mixed_diff_sigmas_adu','correlated_row_lag1','correlated_column_lag1')]
    calibration=json.loads(p.MODEL.read_text('utf8'))
    pedestal,maximum=calibration['log_pedestal'],calibration['real_raw_max']
    incident=(maximum-pedestal)*p.exposure_ratios(p.SOURCE,600)
    hold=np.arange(3,600,10)
    train=np.setdiff1d(np.arange(600),hold)
    ideal=np.load(ideal_path,mmap_mode='r')
    sim_centers=simulated_centers(angles,geom,cfg)
    real_centers=detector_centres(p.SOURCE,[25,136,165])
    with tempfile.TemporaryDirectory(prefix='uih_check_dicom_') as scratch:
        real,tags,_,_=read_real(Path(scratch))
        sim,target=site_values(ideal,real,sim_centers,real_centers,pedestal)
        del real
    weight=fit_hard_fraction(sim,target,incident,train)
    reports=held_transmission(sim,target,incident,weight,hold)
    print('Fitted hard fraction',weight,'holdout distribution losses',
          reports['distribution_log_rmse_before'],reports['distribution_log_rmse_after'],flush=True)
    logs=np.empty(ideal.shape,'f4')
    with tempfile.TemporaryDirectory(prefix='.transmission_',dir=output.parent) as temp:
        stage=Path(temp)/'result'
        stage.mkdir()
        raw=tf.memmap(stage/'projection_noisy_adu.tif',shape=ideal.shape,dtype='uint16',
                      imagej=True,photometric='minisblack',metadata={'axes':'TYX'})
        def frame(i):
            expected=np.float32(pedestal)+np.float32(incident[i])*transmission(ideal[i],weight)
            a=p.digitize(expected,pedestal,maximum)
            b=make_noisy(expected,knots,sigmas,row,col,SEED,i,pedestal,maximum)
            logs[i]=-np.log(np.maximum(a.astype('f4')-pedestal,1)/65535.)
            raw[i]=b
            return int(np.count_nonzero(b==pedestal+1)),int(np.count_nonzero(b==maximum))
        with ThreadPoolExecutor(max_workers=6) as pool:
            counts=list(pool.map(frame,range(600)))
        raw.flush()
        del raw
        clean,dx=p.calibrated_fdk(logs,base,angles,geom,cfg)
        save_volume(stage/'prior_clean.tif',clean,dx)
        with tf.TiffFile(stage/'projection_noisy_adu.tif') as f:
            if len(f.pages)!=600 or f.series[0].shape!=logs.shape or f.series[0].dtype!=np.uint16:
                raise ValueError('Output projection stack did not round-trip')
            for i,page in enumerate(f.pages):
                logs[i]=-np.log(np.maximum(page.asarray().astype('f4')-pedestal,1)/65535.)
        noisy,dx=p.calibrated_fdk(logs,base,angles,geom,cfg)
        save_volume(stage/'prior_noisy.tif',noisy,dx)
        texture=image_metrics(stage,clean,noisy)
        detail=dict(source=str(INPUT),dicom_pixel_match_views=600,detector_tags=tags,
                    model='I/I0=(1-w)*exp(-p)+w*exp(-0.70*p), effective two-term transmission, not a measured spectrum',
                    hard_attenuation_ratio=HARD_ATTENUATION_RATIO,fit_hard_fraction=weight,
                    fitted_metric='Weighted log-RMSE of unpaired transmission quantiles across five 12-pixel-radius tracked detector regions. Central region double-weighted.',
                    fit_views=train.tolist(),holdout_views=hold.tolist(),heart_transmission_holdout=reports,
                    correlated_noise_reference=str(uih.REFINED_OUT/'results.json'),seed=SEED,
                    baseline=pedestal,clip_hi=maximum,clamped_pixel_counts=np.sum(counts,axis=0).tolist(),
                    voxel_spacing_mm_zyx=list(dx),held_texture_labels=uih.LABELS,heart_texture=texture)
        (stage/'results.json').write_text(json.dumps(detail,indent=2,ensure_ascii=False),encoding='utf8')
        stage.rename(output)
    print('Published',output,texture,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ideal',required=True,type=Path,help='Original-phase forward projection line integrals')
    parser.add_argument('--output',type=Path,default=OUT)
    args=parser.parse_args()
    run(args.ideal,args.output)
