"""Audit the full MARVEL-only training cache before formal GPU training."""
from pathlib import Path
import argparse,hashlib,json,os,statistics
import h5py
import numpy as np
from rstar_marvel.phase_data_v2 import DATA_ROOT,CACHE_ROOT,cache_ready
OLD=Path('/data2/liuyang/proj_2/rstar-stam-pida/data')

def run(a):
    prov=json.loads(a.provenance.read_text())
    for name,expected in [('parent','checkpoint_sha256'),('calibration','calibration_sha256')]:
        if hashlib.sha256(Path(prov[name]).read_bytes()).hexdigest()!=prov[expected]:
            raise ValueError(f'Frozen parent artifact changed: {name}')
    split=json.loads((DATA_ROOT/'scan_split.json').read_text())
    orig=json.loads((OLD/'scan_split.json').read_text())
    if orig!=split:raise ValueError('Original parent split changed')
    inv={r['case_id']:r for r in json.loads((DATA_ROOT/'inventory.json').read_text())['cases']}
    projs={r['case_id']:r for r in json.loads((DATA_ROOT/'projection_manifest.json').read_text())}
    oldrows={r['case_id']:r for r in map(json.loads,(OLD/'manifest.jsonl').read_text().splitlines())}
    rows=[]
    pending=[]
    for s in ('train','val'):
        for cid in split[s]:
            if not cache_ready(a.cache,cid):
                pending.append(cid);continue
            r=json.loads((a.cache/f'{cid}.json').read_text())
            if r['case']!=cid or r['split']!=s or r['parent_sha256']!=prov['checkpoint_sha256'] or r['calibration_sha256']!=prov['calibration_sha256']:
                raise ValueError(f'Cache provenance differs: {cid}')
            if not os.path.samefile(DATA_ROOT/'cases'/cid/'paired.h5',OLD/oldrows[cid]['path']):
                raise ValueError(f'Paired data are not the original parent inode: {cid}')
            st=Path(projs[cid]['path']).stat()
            if [st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns]!=projs[cid]['stat']:
                raise ValueError(f'Projection source changed: {cid}')
            if inv[cid]['paired_sha256']!=oldrows[cid]['sha256']:
                raise ValueError(f'Paired source digest differs: {cid}')
            if r['phase_sum_error']['relative_l2']>1e-4 or r['prior_parity']['relative_l2']>.01:
                raise ValueError(f'Phase additivity or parity differs: {cid}')
            with h5py.File(a.cache/f'{cid}.h5','r') as f:
                phases=tuple(map(int,f.attrs['phases']))
                shape=tuple(inv[cid]['shape_zyx'])
                if (tuple(inv[cid]['phase_labels'])!=phases or tuple(f['parent'].shape)!=(len(phases),*shape)
                        or tuple(f['phase_contrib'].shape)!=(len(phases),*shape) or tuple(f['raw_fdk'].shape)!=shape
                        or f.attrs['case_id']!=cid or f.attrs['split']!=s
                        or f.attrs['parent_sha256']!=prov['checkpoint_sha256'] or f.attrs['calibration_sha256']!=prov['calibration_sha256']
                        or int(sum(f.attrs['phase_view_counts']))!=600 or not all(f.attrs['phase_view_counts']>0)):
                    raise ValueError(f'Cache geometry/phase identity mismatch: {cid}')
                z=shape[0]//2
                raw=f['raw_fdk'][z].astype(np.float64)
                parts=f['phase_contrib'][:,z].astype(np.float64)
                parent=f['parent'][:,z]
                if not all(np.isfinite(v).all() for v in (raw,parts,parent)):raise ValueError(f'Nonfinite cached central data: {cid}')
                rel=float(np.linalg.norm((parts.sum(0)-raw).ravel())/max(np.linalg.norm(raw.ravel()),1e-12))
            rows.append({'case':cid,'split':s,'phase_count':len(phases),'phase_sum_error':r['phase_sum_error']['relative_l2'],
                         'quantized_central_slice_sum_error':rel,'prior_parity':r['prior_parity']['relative_l2'],
                         'parent_psnr_db':r['metrics']['psnr_db'],'cache_bytes':r['cache_bytes']})
            print('VERIFIED',s,cid,flush=True)
    test_cache=[c for c in split['test'] if cache_ready(a.cache,c)]
    if test_cache:raise ValueError('Test cache must not exist prior to model selection')
    if pending and not a.allow_partial:raise ValueError(f'Incomplete train/val cache: {pending}')
    val=[r for r in rows if r['split']=='val'];train=[r for r in rows if r['split']=='train']
    mean_val=statistics.mean(r['parent_psnr_db'] for r in val) if val else None
    if len(val)==len(split['val']) and abs(mean_val-prov['baseline_val_psnr_db'])>1e-5:raise ValueError('Frozen parent baseline changed')
    result={'complete':not pending,'train_scans':len(train),'val_scans':len(val),'val_phases':sum(r['phase_count'] for r in val),
            'baseline_val_psnr_db':mean_val,'expected_baseline_val_psnr_db':prov['baseline_val_psnr_db'],
            'max_phase_sum_error':max(r['phase_sum_error'] for r in rows),'max_quantized_central_slice_sum_error':max(r['quantized_central_slice_sum_error'] for r in rows),
            'pending':pending,'test_cache_count':len(test_cache),'cache_bytes':sum(r['cache_bytes'] for r in rows),'rows':rows}
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False));print({k:v for k,v in result.items() if k!='rows'},flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--provenance',type=Path,required=True);p.add_argument('--cache',type=Path,default=CACHE_ROOT);p.add_argument('--out',type=Path,required=True);p.add_argument('--allow-partial',action='store_true')
    run(p.parse_args())
