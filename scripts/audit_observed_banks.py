"""Prove actual training banks contain only observations and supervised labels."""
import argparse,json,statistics
from pathlib import Path
import h5py,numpy as np
from rstar_marvel.observed_data import DATA_ROOT,ObservedBank,SCHEMA,FIELDS
from scripts.cache_observed_parent import check_provenance

def run(a):
    p=json.loads(a.provenance.read_text());check_provenance(p)
    split=json.loads((DATA_ROOT/'scan_split.json').read_text());rows=[]
    expected=set(split['train']+split['val'])
    actual={x.stem for x in a.banks.glob('*.h5')}
    if actual!=expected:raise ValueError(f'Expected train/val only; missing={sorted(expected-actual)}, extra={sorted(actual-expected)}')
    for s in ('train','val'):
        for c in split[s]:
            b=ObservedBank(a.banks/f'{c}.h5',p)
            if b.cid!=c or b.split!=s or len(b.origins)!=(a.count if s=='train' else len(b.fixed)):raise ValueError('Bank identity/count mismatch')
            with h5py.File(b.path,'r') as f:
                r=json.loads(f.attrs['recipe'])
                if r['schema']!=SCHEMA or set(f)!=set(FIELDS)|{'origins'}:raise ValueError('Prohibited bank input')
                if any(x in r for x in ('fractions','phase_view_counts','calibration_json','coefficients')):raise ValueError('Diagnostic metadata found')
                q=b._read(f,b.origins[0])
                if any(not np.isfinite(q[k]).all() for k in ('parent','sparse','static','target')):raise ValueError('Nonfinite samples')
                if q['parent'].shape!=q['sparse'].shape or q['parent'].shape!=q['target'].shape or q['parent'].shape!=q['valid'].shape:raise ValueError('Shape')
            rows.append(dict(case=c,split=s,phases=len(b.phases),crops=len(b.origins),fields=list(FIELDS)))
            print('VERIFIED',s,c,flush=True)
    out=dict(complete=True,schema=SCHEMA,train_scans=len(split['train']),val_scans=len(split['val']),
             train_crops=sum(r['crops'] for r in rows if r['split']=='train'),val_crops=sum(r['crops'] for r in rows if r['split']=='val'),
             val_phases=sum(r['phases'] for r in rows if r['split']=='val'),test_banks=0,rows=rows)
    a.out.write_text(json.dumps(out,indent=2));print({k:v for k,v in out.items() if k!='rows'},flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--provenance',type=Path,required=True);p.add_argument('--banks',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--count',type=int,default=24);run(p.parse_args())
