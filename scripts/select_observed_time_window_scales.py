"""Select bounded correction strengths from complete original-window validation."""
import argparse,json
from pathlib import Path
from rstar_marvel.observed_data import DATA_ROOT
from rstar_marvel.observed_time_windows import WINDOW_SCHEMA
from rstar_marvel.observed_calibration import choose_joint_validation_scale,choose_multi_residual_scales
p=argparse.ArgumentParser();p.add_argument('--validation',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
v=json.loads((a.validation/'summary.json').read_text());lock=v['lock']
if v['scope']!='val' or v['scans']!=6 or v['phases']!=61 or not v['complete'] or lock['schema']!=WINDOW_SCHEMA or lock['partition']!='contiguous_acquisition_time_only':raise ValueError('Requires complete original-window validation')
ids=json.loads((DATA_ROOT/'scan_split.json').read_text())['val'];rows=[json.loads((a.validation/'cases'/f'{c}.json').read_text()) for c in ids]
if 'coarse_checkpoint_sha256' in lock:r=choose_multi_residual_scales([x['unscaled_multi_moments'] for x in rows]);r['components']=['fine','window','coarse']
else:r=choose_joint_validation_scale([x['unscaled_joint_moments'] for x in rows]);r['components']=['fine','window']
r.update(scope='complete_validation_scale_recommendation_reverify_selected_protocol',adapter_sha256=lock['adapter_sha256']);a.out.write_text(json.dumps(r,indent=2));print(r,flush=True)
