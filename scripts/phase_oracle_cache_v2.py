"""All fixed validation crops, reference-motion diagnostic on exact phase cache."""
import argparse
import json
from pathlib import Path
import statistics
import torch
import numpy as np
from rstar_marvel.phase_data_v2 import DATA_ROOT,CACHE_ROOT,PhaseScan,cache_ready,fixed_target_roi,gpu_sample
from rstar_marvel.bridge import Grid, compose_prior
from rstar_marvel.prepare import Calibration
from scripts.phase_oracle_v2 import ref_fields,psnr

def run(a):
    torch.set_num_threads(4)
    assert torch.cuda.is_available()
    val=json.loads((DATA_ROOT/'scan_split.json').read_text())['val']
    a.out.mkdir(parents=True,exist_ok=True)
    for cid in val:
        if not cache_ready(a.cache,cid):continue
        path=a.out/f'{cid}.json'
        if path.exists():continue
        scan=PhaseScan(cid,'val',a.cache)
        rows=[]
        for i in range(len(scan.fixed)):
            sample=gpu_sample(scan.fixed_patch(i))
            raw=sample['raw']*.02
            parts=sample['parts']*.02
            gt=sample['target']*.02
            static=sample['static']*.02
            grid=Grid.diagonal(raw.shape,scan.spacing)
            cal=Calibration(scan.coeffs,True)
            for t in range(len(scan.phases)):
                roi=fixed_target_roi(sample,t)
                if not roi.any():continue
                fields,before,after=ref_fields(gt,sample['valid'],grid,t,steps=a.steps)
                with torch.no_grad():
                    pred,support=compose_prior(raw,parts,fields,grid,cal)
                    # Remove the tiny difference between archived and replayed FDK.
                    pred=static+pred-cal(raw)
                    pred=torch.where(support,pred,static)
                    base=psnr(static,gt[t],roi)
                    scored=psnr(pred,gt[t],roi)
                    row={'patch':i,'phase':scan.phases[t],'static_prior':base,'reference_motion_prior':scored,
                         'valid_voxels':int(roi.sum()),'coverage':float(support[roi].float().mean()),
                         'registration_before':sum(before),'registration_after':sum(after)}
                rows.append(row)
            print('PATCH',cid,i,'delta',statistics.mean(r['reference_motion_prior']['psnr']-r['static_prior']['psnr'] for r in rows if r['patch']==i),flush=True)
        n=sum(r['valid_voxels'] for r in rows)
        base=sum(r['static_prior']['mse']*r['valid_voxels'] for r in rows)/n
        new=sum(r['reference_motion_prior']['mse']*r['valid_voxels'] for r in rows)/n
        result={'case':cid,'patches':len(scan.fixed),'rows':rows,'static_psnr':10*np.log10(.05**2/base),'reference_psnr':10*np.log10(.05**2/new),
                'delta_psnr':10*np.log10(base/new),'coverage':statistics.mean(r['coverage'] for r in rows)}
        tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2,allow_nan=False));tmp.replace(path)
        print('SCAN',cid,'delta',result['delta_psnr'],'coverage',result['coverage'],flush=True)
    items=[json.loads(p.read_text()) for p in a.out.glob('round*_*.json')]
    if items:
        summary={'scans':len(items),'patches':sum(x['patches'] for x in items),'phase_patches':sum(len(x['rows']) for x in items),
                 'scan_equal_prior_delta_db':statistics.mean(x['delta_psnr'] for x in items),'coverage':statistics.mean(x['coverage'] for x in items),
                 'complete':len(items)==6,'scope':'offline GT-derived approximate registration only; not inference'}
        (a.out/'summary.json').write_text(json.dumps(summary,indent=2))
        print(summary,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,default=CACHE_ROOT);p.add_argument('--out',type=Path,required=True);p.add_argument('--steps',type=int,default=65)
    run(p.parse_args())
