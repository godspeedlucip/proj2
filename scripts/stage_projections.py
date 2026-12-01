"""Reuse already-validated raw projections for every original RSTAR4D scan."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path

import h5py
import numpy as np
from stage_heart_main import ROOT, OLD, HEART, SPLIT, build_projection_phase_mapping, json_read

RECON_COMPARISON = Path('/data2/liuyang/proj_2/recon_comparison/data/train_raw_projections')
RECON_CONTRAST = Path('/data2/liuyang/proj_2/recon_constrast/data/projections')


def stage(output):
    split = json_read(SPLIT)
    rows=[json.loads(line) for line in (OLD/'manifest.jsonl').read_text().splitlines() if line]
    owners={case:k for k,values in split.items() for case in values}
    result=[]
    for row in rows:
        cid=row['case_id']; key=owners[cid]
        old=(RECON_COMPARISON if key=='train' else RECON_CONTRAST)/(cid+'.h5')
        paired=OLD/row['path']
        with h5py.File(paired,'r') as f:
            meta=json.loads(f.attrs['metadata_json']); shape=f['prior'].shape
        cfg=meta['original_reconstruction_config']; s=cfg['settings']; n=s['n_projections']
        labels=meta['phase_labels']; mapping=build_projection_phase_mapping(cfg['cycle_csv']['path'],len(labels),
            min_phase=s['min_phase'],max_phase=s['max_phase'],phase_labels=labels,n_projections=n,angle_span_deg=s['angle_span_deg'])
        with h5py.File(old,'r') as f:
            g=json.loads(f.attrs['geometry_json']); proj=f['mixed_line_integral']
            expected={'DSO':s['dso_mm'],'DSD':s['dsd_mm'],'nDetector':[s['n_detector_rows'],s['n_detector_cols']],
                      'dDetector':[s['d_detector_row_mm'],s['d_detector_col_mm']], 'source_shape_zyx':meta['source_shape_zyx'],
                      'source_spacing_zyx_mm':meta['used_spacing_zyx_mm'],'source_offOrigin_zyx_mm':meta['source_offOrigin_zyx_mm'],
                      'target_shape_zyx':shape,'target_spacing_zyx_mm':meta['output_spacing_zyx_mm'],
                      'target_intensity_calibration':meta['calibration']['coefficients'],'angular_range_deg':s['angle_span_deg']}
            for k,v in expected.items():
                if not np.allclose(g[k],v,rtol=1e-5,atol=1e-6):
                    raise ValueError(f'{cid}: incompatible geometry field {k}')
            source=HEART/f"{row['round']}_contrast_recon"/row['biological_animal_id']/row['series']
            if Path(g['source']).resolve()!=source.resolve():
                raise ValueError(f'{cid}: wrong projection source')
            if proj.shape!=(n,*expected['nDetector']) or proj.dtype!=np.float32 or not np.array_equal(f['state_label'][:],[p.phase_label for p in mapping]) or not np.allclose(f['angles_rad'][:],[np.deg2rad(p.angle_deg) for p in mapping],rtol=1e-6,atol=1e-7):
                raise ValueError(f'{cid}: inconsistent projection settings/labels')
            if float(f.attrs['fdk_replay_max_abs_error'])!=0.0 or not np.isfinite(proj[::max(1,n//8)]).all():
                raise ValueError(f'{cid}: previous FDK replay or current projection sample failed')
        dest=output/'cases'/cid/'projections.h5';dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists():
            if not os.path.samefile(old,dest):raise ValueError(f'{cid}: existing projection is not from the verified source')
        else: os.link(old,dest)
        stat=dest.stat()
        result.append(dict(case_id=cid,split=key,path=str(dest),source=str(old),stat=[stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns],geometry=g))
        print(f'{len(result)}/{len(rows)} {cid}: 600 source views verified',flush=True)
    out=output/'projection_manifest.json';tmp=out.with_suffix('.json.tmp');tmp.write_text(json.dumps(result,indent=2));tmp.replace(out)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);stage(p.parse_args().output)
