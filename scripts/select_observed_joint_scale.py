"""Select bounded fine/coarse correction strengths on complete validation only."""
import argparse,json
from pathlib import Path
from rstar_marvel.observed_data import DATA_ROOT,SCHEMA
from rstar_marvel.observed_coarse import COARSE_SCHEMA
from rstar_marvel.observed_calibration import choose_joint_validation_scale

p=argparse.ArgumentParser();p.add_argument('--validation',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
v=json.loads((a.validation/'summary.json').read_text());lock=v['lock']
if v['scope']!='val' or v['scans']!=6 or v['phases']!=61 or not v['complete'] or lock['schema']!=SCHEMA or lock.get('coarse_schema')!=COARSE_SCHEMA:raise ValueError('Need complete six-scan no-PAR fine/coarse validation')
ids=json.loads((DATA_ROOT/'scan_split.json').read_text())['val']
m=[json.loads((a.validation/'cases'/f'{c}.json').read_text())['unscaled_joint_moments'] for c in ids]
r=choose_joint_validation_scale(m);r.update(scope='validation_joint_scale_recommendation_reverify_actual_metrics',checkpoint_sha256=lock['checkpoint_sha256'],coarse_checkpoint_sha256=lock['coarse_checkpoint_sha256'])
a.out.write_text(json.dumps(r,indent=2));print(r,flush=True)
