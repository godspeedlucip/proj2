"""Fixed-validation labelled error decomposition; never used in production inference.

The outputs are diagnostic aggregate numbers, not images/checkpoints. Oracle
corrections are computed from labels only to identify which error component
would have to be reduced to attain the target. No PAR is used.
"""
from pathlib import Path
import argparse,json,math,statistics
import numpy as np
from scipy.ndimage import gaussian_filter
from rstar_marvel.observed_data import DATA_ROOT,ObservedBank,SCHEMA

def psnr(sse,n):return 10*math.log10(2.5**2/max(sse/n,1e-15))

def run(a):
    p=json.loads(a.provenance.read_text());splits=json.loads((DATA_ROOT/'scan_split.json').read_text())
    rows=[]
    for cid in splits['val']:
        bank=ObservedBank(a.banks/f'{cid}.h5',p);total=0;errs={k:0. for k in ('parent','oracle_shared','oracle_phase','oracle_coarse1','oracle_coarse2','oracle_coarse4','oracle_shared_coarse2')}
        for origin in bank.fixed:
            s=bank.resident(origin);valid=s['valid'];e=s['parent']-s['target'];seq=(slice(None),*s['center']);roi=valid[seq]
            weights=valid.astype(np.float32);common=(e*weights).sum(0)/np.maximum(weights.sum(0),1)
            total+=int(roi.sum())
            def add(name,value):errs[name]+=float(np.square(value[seq][roi]).sum(dtype=np.float64))
            add('parent',e);add('oracle_shared',e-common);add('oracle_phase',np.broadcast_to(common,e.shape))
            for sig in (1,2,4):
                sm=gaussian_filter(e*weights,(0,sig,sig,sig),mode='nearest')/np.maximum(gaussian_filter(weights,(0,sig,sig,sig),mode='nearest'),1e-6)
                add(f'oracle_coarse{sig}',e-sm)
            cw=weights.sum(0);sm=gaussian_filter(common*cw,2,mode='nearest')/np.maximum(gaussian_filter(cw,2,mode='nearest'),1e-6)
            add('oracle_shared_coarse2',e-sm)
            bank._resident.pop(origin,None)
        base=psnr(errs['parent'],total)
        row={'case':cid,'base_psnr_db':base,'voxels':total,'oracle_gain_db':{k:psnr(v,total)-base for k,v in errs.items() if k!='parent'},'shared_energy_fraction':errs['oracle_phase']/errs['parent']}
        print(row,flush=True);rows.append(row)
    summary=dict(scope='label_error_budget_diagnostic_only',schema=SCHEMA,scans=len(rows),mean_shared_energy_fraction=statistics.mean(x['shared_energy_fraction'] for x in rows),mean_oracle_gain_db={k:statistics.mean(x['oracle_gain_db'][k] for x in rows) for k in rows[0]['oracle_gain_db']},rows=rows)
    a.out.write_text(json.dumps(summary,indent=2));print(summary['mean_shared_energy_fraction'],summary['mean_oracle_gain_db'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--provenance',type=Path,required=True);p.add_argument('--banks',type=Path,required=True);p.add_argument('--out',type=Path,required=True);run(p.parse_args())
