"""Choose independent shot/read noise for the original cardiac phases using actual Hann FDK reconstructions."""
import argparse
import csv
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import nnls
import tifffile as tf

import preview_poisson_gaussian as pg
from preview_b_motion import write_comparison

ORIGINAL=pg.OUT/'original_p1.0_g1.0'
DEFAULT_OUTPUT=pg.OUT/'original_tuned'
SEED=20261207
SECOND_SEED=20261218
CHECK_SEED=20261229
TRAIN=np.arange(0,600,10)
HOLD=np.arange(7,600,10)
OFFSETS={'fit':[-1,0,1],'hold':[-4,-3,3,4]}
COLS=['projection_'+str(i) for i in range(6)]+['blood_fine','blood_smoothed','tissue_fine','tissue_smoothed']
WEIGHTS=np.r_[np.full(6,1/18),np.full(4,1/6)]


def recons_texture(volume,real,split):
    centers=[(25,136,165),(64,86,114)] if real else [(225,138,142),(233,95,85)]
    dz,dy=(.875,120*.8/.7/256) if real else (pg.SPACING[0],pg.SPACING[-1])
    values=[]
    for (cz,cy,cx),radius in zip(centers,[4.,5.]):
        indices=cz+np.rint(np.array(OFFSETS[split])*.875/dz).astype(int)
        a=volume[indices,cy-30:cy+31,cx-30:cx+31]
        y,x=np.ogrid[-30:31,-30:31]
        inside=(y*y+x*x)*dy**2<=radius**2
        for presmooth in (0,.55):
            v=gaussian_filter(a,(0,presmooth/dy,presmooth/dy)) if presmooth else a
            high=v-gaussian_filter(v,(0,1.5/dy,1.5/dy))
            roi=high[:,inside]
            mad=1.4826*np.median(abs(roi-np.median(roi,axis=1,keepdims=True)),axis=1)
            values.append(float(np.median(mad)))
    return np.asarray(values)


def objective(measured,target):
    return float(np.sqrt(np.dot(WEIGHTS,np.log(measured/target)**2)))


def raw_quality(folder,pedestal,maximum):
    stats={}
    paths={'baseline':ORIGINAL/'projection_pg_adu.tif','selected':folder/'projection_pg_tuned_adu.tif',
           'real':pg.SOURCE/'proj_quality_check.tif'}
    for name,path in paths.items():
        floors=high=total=0
        with tf.TiffFile(path) as f:
            for page in f.pages:
                raw=page.asarray()
                floors+=np.count_nonzero(raw<=pedestal+1)
                high+=np.count_nonzero(raw>=maximum)
                total+=raw.size
        stats[name]={'pixels':total,'floor_fraction':floors/total,'upper_limit_fraction':high/total}
    return stats


def solve(work,output):
    if output.exists(): raise FileExistsError(output)
    cfg=pg.load_series_settings(pg.SETTINGS/'round1_heart_gt_settings.csv')[pg.CASE]
    series=pg.ROOT/'data/pig/AHFP-Round-1'/pg.CASE
    base=pg.nominal_geometry(series,cfg)
    angles,geom=pg.measured_geometry(pg.SOURCE,600)
    if not (work/'ideal.npy').exists():
        pg.make_projections(work/'ideal.npy',series,cfg,pg.SETTINGS/'cycle.csv',angles,geom)
    model=json.loads((ORIGINAL/'parameters.json').read_text('utf8'))
    g0,s0=model['baseline_gain_adu_per_count'],model['baseline_read_noise_sd_adu']
    b,mx=model['pedestal'],model['maximum']
    incident=(mx-b)*pg.exposure_ratios(pg.SOURCE,600)
    ideal=np.load(work/'ideal.npy',mmap_mode='r')
    signal=np.empty_like(ideal,subok=False)
    clean=tf.memmap(ORIGINAL/'projection_clean_adu.tif')
    for k,p in enumerate(ideal):
        signal[k]=incident[k]*np.exp(-p)
        if not np.array_equal(pg.digitize(b+signal[k],b,mx),clean[k]):
            raise ValueError(f'Clean baseline mismatch in view {k}')
    del clean,ideal
    real=tf.memmap(pg.SOURCE/'recon_quality_check_heart_fov137p14_right20pct.tif')
    with tf.TiffFile(pg.SOURCE/'proj_quality_check.tif') as f:
        train_ref=pg.summarize_blocks([pg.block_observations(f.pages[k].asarray()) for k in TRAIN])
    target=np.r_[train_ref[:,1],recons_texture(real,True,'fit')]
    log=np.empty_like(signal)
    history={}; comparison_volume=ORIGINAL/'heart_motion_poisson_gaussian.tif'
    def evaluate(p,h,seed=SEED,raw_path=None,with_hold=False):
        key=(round(p,3),round(h,3),seed)
        if key in history and not with_hold: return history[key]
        wanted=set(TRAIN)|(set(HOLD) if with_hold else set())
        rawmap=None
        if raw_path is not None:
            rawmap=tf.memmap(raw_path,shape=signal.shape,dtype='uint16',imagej=True,
                             photometric='minisblack',metadata={'axes':'TYX'})
        def frame(k):
            raw=pg.sample_raw(signal[k],g0*p*p,s0*h,b,mx,seed,k)
            if rawmap is not None: rawmap[k]=raw
            log[k]=-np.log(np.maximum(raw.astype('f4')-b,1)/65535.)
            return pg.block_observations(raw) if k in wanted else None
        with ThreadPoolExecutor(max_workers=6) as executor:
            blocks=list(executor.map(frame,range(600)))
        if rawmap is not None: rawmap.flush();del rawmap
        vol,dx=pg.calibrated_fdk(log,base,angles,geom,cfg)
        if p==h==1 and seed==SEED:
            if not np.allclose(vol,tf.memmap(comparison_volume),atol=1e-7,rtol=0):
                raise ValueError('Published 1x reconstruction not reproduced')
        train_table=pg.summarize_blocks([blocks[k] for k in TRAIN])
        vec=np.r_[train_table[:,1],recons_texture(vol,False,'fit')]
        row={'p':float(p),'h':float(h),'seed':seed,'score':objective(vec,target),'metrics':vec.tolist()}
        history[key]=row
        print(f'p={p:.3f} h={h:.3f} seed={seed} score={row["score"]:.4f}',flush=True)
        if with_hold:
            row['hold_detector']=pg.summarize_blocks([blocks[k] for k in HOLD]).tolist()
            row['hold_texture']=recons_texture(vol,False,'hold').tolist()
            if raw_path is not None:
                path=raw_path.with_name('prior_pg_tuned.tif')
                tf.imwrite(path,vol,imagej=True,resolution=(1/dx[2],1/dx[1]),
                           metadata={'axes':'ZYX','unit':'mm','spacing':dx[0]})
                if not np.array_equal(tf.memmap(path),vol): raise ValueError('Reconstruction TIFF validation failed')
        return row

    # Exact full-volume reconstructions at a coarse grid. Use a nonnegative
    # variance-response fit only to propose a local refinement; rank actual runs.
    for p,h in [(1,1)]+[(p,h) for p in (.8,1.15,1.5) for h in (1.,3.,5.)]+[(1.7,1.7)]:
        evaluate(p,h)
    rows=list(history.values())
    design=np.array([[1,r['p']**2,r['h']**2] for r in rows])
    relative=np.array([r['metrics'] for r in rows])/target
    coefs=np.stack([nnls(design,v**2)[0] for v in relative.T])
    pgrid,hgrid=np.meshgrid(np.arange(.50,2.01,.025),np.arange(0,7.01,.10))
    grid=np.column_stack([np.ones(pgrid.size),pgrid.ravel()**2,hgrid.ravel()**2])
    approx=np.sqrt(np.maximum(grid@coefs.T,1e-12))
    best=np.argmin(np.log(approx)**2@WEIGHTS)
    pc,hc=round(float(pgrid.ravel()[best]),2),round(float(hgrid.ravel()[best]),1)
    for p in (pc-.10,pc,pc+.10):
        for h in (max(0,hc-.65),hc,hc+.65):
            evaluate(round(p,3),round(h,3))
    first=sorted(history.values(),key=lambda r:r['score'])[:4]
    pairs=[(r['p'],r['h']) for r in first]
    for p,h in set(pairs+[(1.,1.)]):
        evaluate(p,h,SECOND_SEED)
    def mean_fit(pair):
        return np.mean([history[(*pair,seed)]['score'] for seed in (SEED,SECOND_SEED)])
    chosen=min(pairs+[(1.,1.)],key=mean_fit)
    print('Fixed choice before holdout:',chosen,flush=True)
    with tf.TiffFile(pg.SOURCE/'proj_quality_check.tif') as f:
        hold_ref=pg.summarize_blocks([pg.block_observations(f.pages[k].asarray()) for k in HOLD])
    ref_texture=recons_texture(real,True,'hold')
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent,prefix='.publish_pg_') as tmp:
        stage=Path(tmp)/'publish';stage.mkdir()
        selected=evaluate(*chosen,SEED,raw_path=stage/'projection_pg_tuned_adu.tif',with_hold=True)
        baseline=evaluate(1.,1.,SEED,with_hold=True)
        alt=evaluate(*chosen,CHECK_SEED,with_hold=True)
        base_alt=evaluate(1.,1.,CHECK_SEED,with_hold=True)
        hold_target=np.r_[hold_ref[:,1],ref_texture]
        for row in (selected,baseline,alt,base_alt):
            a=np.asarray(row['hold_detector'])
            row['hold_score']=objective(np.r_[a[:,1],row['hold_texture']],hold_target)
            row['hold_projection_mean_abs_pct']=float(np.mean(np.abs(100*(a[:,1]/hold_ref[:,1]-1))))
            row['hold_texture_mean_abs_pct']=float(np.mean(np.abs(100*(row['hold_texture']/ref_texture-1))))
        with tf.TiffFile(stage/'projection_pg_tuned_adu.tif') as f:
            if len(f.pages)!=600 or f.series[0].shape!=signal.shape: raise ValueError('Invalid raw projection stack')
            readback=pg.summarize_blocks([pg.block_observations(f.pages[k].asarray()) for k in HOLD])
            if not np.array_equal(readback,selected['hold_detector']): raise ValueError('Projection TIFF validation failed')
        with (stage/'search.csv').open('w',encoding='utf8',newline='') as f:
            writer=csv.writer(f);writer.writerow(['poisson_scale','gaussian_scale','seed','fit_score',*COLS])
            for r in history.values():writer.writerow([r['p'],r['h'],r['seed'],r['score'],*r['metrics']])
        summary=dict(poisson_scale=chosen[0],gaussian_scale=chosen[1],gain_adu_per_count=g0*chosen[0]**2,
            read_sd_adu=s0*chosen[1],baseline_gain=g0,baseline_read_sd=s0,motion_source='original',
            seed=SEED,repeat_seed=CHECK_SEED,projection_fit_indices=TRAIN.tolist(),projection_hold_indices=HOLD.tolist(),
            recon_offsets_in_units_of_0_875_mm=OFFSETS,core_roi_radius_mm=4,tissue_roi_radius_mm=5,
            metric_labels=COLS,fit_target=target.tolist(),hold_detector_ref=hold_ref.tolist(),
            hold_texture_ref=ref_texture.tolist(),objective_weights=WEIGHTS.tolist(),
            objective='Root mean squared log amplitude ratio, 2/3 weight on four FDK texture measures, 1/3 on six detector highpass bins. Ranking uses full FDK on first seed and repeats for top four on second seed.',
            independent_roi_description='Same case and two ROIs on different axial slices, no independent animal. Fine=I-Gaussian(1.5 mm); smoothed=Gaussian(0.55 mm) followed by same highpass. Per-ROI robust MAD median across slices.',
            confirmed_candidates=[{'p':p,'h':h,'two_seed_fit':float(mean_fit((p,h)))} for p,h in pairs+([(1.,1.)] if (1.,1.) not in pairs else [])],
            selected=selected,baseline=baseline,selected_alt_seed=alt,baseline_alt_seed=base_alt,
            clean_reference=str(ORIGINAL/'projection_clean_adu.tif'),raw_quality=raw_quality(stage,b,mx))
        (stage/'parameters.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
        tuned=tf.memmap(stage/'prior_pg_tuned.tif')
        cols=[('原始标定 · 1× / 1×',tf.memmap(comparison_volume)[225],pg.SPACING[1],(138,152),(146,179)),
              (f'调节后 · {chosen[0]:g}× / {chosen[1]:g}×',tuned[225],pg.SPACING[1],(138,152),(146,179)),
              ('真实采集 · 第 26 页',real[25],120*.8/.7/256,(136,175),(144,201))]
        write_comparison(stage/'comparison.png','调节投影噪声后，重建纹理有多接近真实？',
            '左、中列使用相同的原始心脏时相与第 226 页。上排视野 80 × 80 mm，共用灰度窗 0.009–0.039。',cols,
            80,32,[(.009,.039),(.014,.039)],'倍率顺序为泊松、高斯。两份数据来自不同个体。')
        del cols,tuned
        stage.rename(output)
    print('Published',output,'Baseline and selected holdout',baseline['hold_score'],selected['hold_score'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    args=parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='pg_original_fit_') as temp:
        solve(Path(temp),args.output)
