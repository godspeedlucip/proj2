"""Recommend one residual scale from complete validation only; rerun selected protocol."""
import argparse,json
from pathlib import Path
from rstar_marvel.observed_data import DATA_ROOT,SCHEMA
from rstar_marvel.observed_calibration import choose_validation_scale

p=argparse.ArgumentParser();p.add_argument('--validation',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
a=p.parse_args()
v=json.loads((a.validation/'summary.json').read_text())
if v['scope']!='val' or v['scans']!=6 or v['phases']!=61 or not v['complete'] or v['lock']['schema']!=SCHEMA:
    raise ValueError('Need complete observation-only six-scan validation')
ids=json.loads((DATA_ROOT/'scan_split.json').read_text())['val']
m=[json.loads((a.validation/'cases'/f'{c}.json').read_text())['unscaled_residual_moments'] for c in ids]
r=choose_validation_scale(m);r.update(scope='validation_scale_recommendation_reverify_actual_metrics',checkpoint_sha256=v['lock']['checkpoint_sha256'])
a.out.write_text(json.dumps(r,indent=2));print(r)
