"""Create an inference-only weight-average candidate; no images or labels accessed."""
from pathlib import Path
import argparse,json,os,torch
from rstar_marvel.observed_data import DATA_ROOT
from rstar_marvel.observed_weight_average import average_observed_checkpoints
from scripts.cache_observed_parent import sha,check_provenance

def main(a):
    torch.set_num_threads(2)
    p=json.loads(a.provenance.read_text());check_provenance(p)
    split=json.loads((DATA_ROOT/'scan_split.json').read_text())
    c=[torch.load(x,map_location='cpu',weights_only=True) for x in a.checkpoints]
    q=average_observed_checkpoints(c,[sha(x) for x in a.checkpoints],a.weights,split['train'],split['val'],p['checkpoint_sha256'],p['calibration_sha256'])
    a.out.parent.mkdir(parents=True,exist_ok=True)
    if a.out.exists():raise FileExistsError(a.out)
    tmp=a.out.with_suffix('.tmp');torch.save(q,tmp);os.replace(tmp,a.out)
    print(a.out,sha(a.out),q['protocol']['weight_average'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--provenance',type=Path,required=True);p.add_argument('--checkpoints',type=Path,nargs='+',required=True);p.add_argument('--weights',type=float,nargs='+',required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
