"""Lock one disclosed historical test repeat using only complete validation."""
from pathlib import Path
import argparse,json
from rstar_marvel.observed_calibration import validate_final_repeat_selection
from scripts.cache_observed_parent import sha,atomic_json

def main(a):
    first=json.loads(a.first_selection.read_text());v=json.loads(a.validation.read_text())
    record=dict(schema='observed_final_historical_repeat_v1',first_selection_sha256=sha(a.first_selection),
                validation_sha256=sha(a.validation),validation_gain=v['delta_psnr_db'],lock=v['lock'],
                test_used_for_selection=False,repeat_not_independent=True,
                selection_basis='final strongest complete actual full-volume validation after all predeclared train/validation-only selection experiments; same historical test is reused once, not a new independent holdout')
    validate_final_repeat_selection(first,v,record,sha(a.first_selection),sha(a.validation))
    if a.out.exists():raise FileExistsError(a.out)
    atomic_json(a.out,record);print(record,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--first-selection',type=Path,required=True);p.add_argument('--validation',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
