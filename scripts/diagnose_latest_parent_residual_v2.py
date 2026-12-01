"""Offline fixed-validation analysis of common/phase-specific residual energies.

GT is used only to calculate diagnostic ceilings; no coefficients or target
images from this script are used by deployment.
"""
from pathlib import Path
import argparse,json,statistics
import numpy as np
import h5py
from rstar_marvel.phase_data_v2 import DATA_ROOT,CACHE_ROOT,SCALE

def run(a):
    split=json.loads((DATA_ROOT/'scan_split.json').read_text())
    rows=[]
    for cid in split['val']:
        paths=sorted((DATA_ROOT/'patch_cache'/cid).glob('patch_*'))
        s0=s1=0.;n=0;phase_gt=phase_pred=0.;observations=0
        with h5py.File(DATA_ROOT/'cases'/cid/'paired.h5','r') as f,h5py.File(a.cache/f'{cid}.h5','r') as g:
            for path in paths:
                m=json.loads((path/'cache.json').read_text());origin=m['origin_zyx'];shape=m['grid']['shape']
                roi=tuple(slice(x,x+y) for x,y in zip(origin,shape));seq=(slice(None),*roi)
                gt=f['target'][seq].astype('float64')
                parent=g['parent'][seq].astype('float64')*SCALE
                valid=f['valid_mask'][seq].astype(bool)
                err=(gt-parent)
                shared=(err*valid).sum(0)/np.maximum(valid.sum(0),1)
                s0+=float(np.square(err[valid]).sum())
                s1+=float(np.square((err-shared[None])[valid]).sum())
                n+=int(valid.sum())
                common=valid.all(0)
                if common.any():
                    phase_gt+=float(gt.var(0)[common].sum())
                    phase_pred+=float(parent.var(0)[common].sum())
                    observations+=int(common.sum())
        row={'case':cid,'valid_voxels':n,'parent_psnr':10*np.log10(.05**2*n/s0),
             'oracle_common_residual_psnr':10*np.log10(.05**2*n/s1),
             'oracle_common_gain_db':10*np.log10(s0/s1),'common_residual_sse_fraction':1-s1/s0,
             'gt_mean_phase_variance':phase_gt/observations,'parent_mean_phase_variance':phase_pred/observations}
        rows.append(row);print(row,flush=True)
    summary={'scans':6,'patches':24,'scope':'GT-derived offline ceiling, no coefficients used at inference',
             'mean_common_residual_sse_fraction':statistics.mean(r['common_residual_sse_fraction'] for r in rows),
             'mean_oracle_common_gain_db':statistics.mean(r['oracle_common_gain_db'] for r in rows),'rows':rows}
    a.out.write_text(json.dumps(summary,indent=2,allow_nan=False))
    print(summary['mean_common_residual_sse_fraction'],summary['mean_oracle_common_gain_db'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,default=CACHE_ROOT);p.add_argument('--out',type=Path,required=True)
    run(p.parse_args())
