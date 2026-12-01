"""Recreate one actual acquisition, check original prior and MARVEL PAR additivity on a patch."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import sys
import time

import h5py
import numpy as np
import torch

from rstar_marvel.bridge import Grid
from rstar_marvel.case import ViewTable
from rstar_marvel.prepare import Calibration, ContributionPreparer, sum_error
from rstar_marvel.tigre_fdk import TigreFDK
from rstar_marvel.windows import ShortScan, select_windows

ROOT = Path('/data1/liuyang/proj_2')
GEN = ROOT / 'prior/gen_data/proj2'
sys.path.insert(0, str(GEN))
from generate_round1_contrast_recon import MedicalImageTool, TigreTool, calibrated_volume, phase_indices


def read_scan(path):
    with h5py.File(path,'r') as f:
        meta = json.loads(f.attrs['metadata_json'])
        shape = tuple(f['prior'].shape)
    config=meta['original_reconstruction_config']
    return meta,shape,config


def recreate_projections(paired, output):
    if output.exists():
        return np.load(output, mmap_mode='r')
    meta,shape,config=read_scan(paired)
    labels=tuple(meta['phase_labels'])
    settings=config['settings']
    n=settings['n_projections']
    detector=(settings['n_detector_rows'],settings['n_detector_cols'])
    bytes_wanted=n*int(np.prod(detector))*4
    if shutil.disk_usage(output.parent).free < bytes_wanted + 15*(1024**3):
        raise RuntimeError('Insufficient free space for projection cache')
    indices=phase_indices(Path(config['cycle_csv']['path']), labels, n_projections=n,
                          angle_span_deg=settings['angle_span_deg'], min_phase=settings['min_phase'],
                          max_phase=settings['max_phase'])
    tool=TigreTool()
    geom=tool.set_geometry(volume_shape=meta['source_shape_zyx'], voxel_spacing=meta['used_spacing_zyx_mm'],
                           n_detector=detector, d_detector=(settings['d_detector_row_mm'],settings['d_detector_col_mm']),
                           dso=settings['dso_mm'],dsd=settings['dsd_mm'])
    geom.offOrigin=np.asarray(meta['source_offOrigin_zyx_mm'],dtype=np.float32)
    angles=tool.set_angles(0.,settings['angle_span_deg'],n)
    source=ROOT/'data/Pig_4D_Cardiac_CT'/f"AHFP-Round-{meta['scan_id'].split('_')[0].removeprefix('round')}"
    # Paths and metadata originate from the verified matching original GT configuration.
    source=source/meta['biological_animal_id']/meta['scan_id'].split(meta['biological_animal_id']+'_',1)[1]
    start=time.perf_counter()
    temp=output.with_suffix('.tmp.npy')
    projections=np.lib.format.open_memmap(temp,mode='w+',dtype=np.float32,shape=(n,*detector))
    for label in labels:
        path=source/f'IM{label:05d}_ct.nii.gz'
        image=MedicalImageTool.read(path)
        hu=np.asarray(image.data,dtype=np.float32)
        if tuple(hu.shape)!=tuple(meta['source_shape_zyx']):
            raise ValueError(f'Incorrect source CT shape {path}')
        mu=calibrated_volume(hu,np.poly1d([1.,0.]),0.,0.,apply_air_threshold=False)
        selected=indices[label]
        projection=TigreTool.project_tigre(mu,geom,angles[selected])
        if not np.isfinite(projection).all() or projection.shape!=(len(selected),*detector):
            raise ValueError('Projection contains nonfinite values or wrong shape')
        projections[selected]=projection
        projections.flush()
        print(f'Projected phase={label}, views={len(selected)}, elapsed={time.perf_counter()-start:.1f}s',flush=True)
        del image,hu,mu,projection
    del projections
    temp.replace(output)
    return np.load(output,mmap_mode='r')


def preflight(paired,output):
    output.mkdir(parents=True,exist_ok=True)
    if torch.cuda.device_count()!=1:
        raise RuntimeError('Expose exactly one chosen physical CUDA device')
    print('CUDA:',torch.cuda.get_device_name(0),flush=True)
    proj=recreate_projections(paired,output/'projections.npy')
    meta,shape,cfg=read_scan(paired)
    labels=tuple(meta['phase_labels'])
    s=cfg['settings']; n=s['n_projections']; spacing=meta['output_spacing_zyx_mm']
    angles=TigreTool.make_angles(n,0.,s['angle_span_deg'])
    ids=phase_indices(Path(cfg['cycle_csv']['path']),labels,n_projections=n,angle_span_deg=s['angle_span_deg'],
                      min_phase=s['min_phase'],max_phase=s['max_phase'])
    values=np.zeros(n,dtype=int)
    for phase,q in ids.items(): values[q]=phase
    views=ViewTable(range(n),np.arange(n,dtype=float),angles,values,time_source='simulated_uniform_view_clock_nominal_not_measured_seconds')
    scan=ShortScan.centered_cone(s['n_detector_cols']*s['d_detector_col_mm'],s['dsd_mm'])
    windows=select_windows(views,scan,labels)
    # Same scanner-wide grid as original reconstruction, then a centered spatial subgrid.
    full_grid=Grid.diagonal(shape,spacing,tuple(-(np.asarray(shape)-1)*np.asarray(spacing)/2))
    patch_shape=(16,64,64)
    origin=tuple((a-b)//2 for a,b in zip(shape,patch_shape))
    region=tuple(slice(a,a+b) for a,b in zip(origin,patch_shape))
    grid=full_grid.subgrid(region)
    spec={'grid':asdict(grid),'detector_shape_vu':list(proj.shape[1:]),
          'detector_spacing_vu_mm':[s['d_detector_row_mm'],s['d_detector_col_mm']],
          'dso_mm':s['dso_mm'],'dsd_mm':s['dsd_mm'],
          'padding_vu':[s['padding_row_pixels'],s['padding_col_pixels']]}
    backend,_=TigreFDK.from_manifest(spec)
    preparer=ContributionPreparer(proj,views,grid,backend,'raw_mu')
    calib=Calibration(tuple(meta['calibration']['coefficients']),True)
    with h5py.File(paired,'r') as f:
        original=f['prior'][region]
    comparison=sum_error(original,calib(preparer.full_fdk))
    print('Original prior comparison',comparison,flush=True)
    selected=windows[len(windows)//2]
    prepared=preparer.prepare_target(selected,audit=True)
    report={'case_id':meta['scan_id'],'crop_origin':origin,'crop_shape':patch_shape,
            'prior_difference':asdict(comparison),'short_additivity':asdict(prepared.short_error),
            'full_additivity':asdict(prepared.full_error),'window':asdict(selected),
            'gt_direct_phase_labels':labels,'projection_shape':list(proj.shape)}
    (output/'audit.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps({k:report[k] for k in ('case_id','prior_difference','short_additivity','full_additivity')}),flush=True)
    if comparison.relative_l2>0.01 or max(prepared.short_error.relative_l2,prepared.full_error.relative_l2)>0.001:
        raise RuntimeError('Preflight numerical mismatch: inspect audit.json before training')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('paired',type=Path);parser.add_argument('output',type=Path)
    args=parser.parse_args();preflight(args.paired,args.output)
