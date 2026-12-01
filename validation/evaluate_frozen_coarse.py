"""Score a preselected train-only coarse calibration on all six validation scans."""
import argparse
from pathlib import Path
import torch
from rstar4d.utils.io import sha256,atomic_json,read_json
from validation.coarse_calibration import load_coarse_profiles,evaluate


def run(calibration,roots,out,manifest,split_path):
    ck=torch.load(calibration,map_location='cpu',weights_only=True);p=ck['protocol']
    if ck['kind']!='coarse_prior_calibration' or p['manifest_sha256']!=sha256(manifest) or p['split_sha256']!=sha256(split_path) or p['val_count']!=0 or p['val_case_ids'] or not p['train_case_ids']:
        raise ValueError('Expected frozen train-only calibration with locked data')
    train,val,names,block,host=load_coarse_profiles(roots,manifest,split_path,len(p['train_case_ids']))
    if ck['host_sha256']!=host or ck['feature_names']!=names or ck['block_zyx']!=list(block) or not set(p['train_case_ids'])<={x.case_id for x in train}:
        raise ValueError('Calibration checkpoint and collected profiles differ')
    result={'scope':'frozen training-selected calibration; all six complete validation scans, exact physical-equivalent block moments; no test',
        'calibration_sha256':sha256(calibration),'host_sha256':host,'selected_by_train_group_cv':ck['summary']['selected_by_train_group_cv'],'train_count':p['train_count'],
        'train_cv_delta_psnr_db':ck['summary']['train_cv_delta_psnr_db'],'val_count':len(val),'validation':evaluate(ck['model'],val)}
    atomic_json(out,result);print(result,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--calibration',type=Path,required=True);p.add_argument('--profiles',type=Path,nargs='+',required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--manifest',type=Path,default=Path('/data2/liuyang/proj_2/rstar-stam-pida/data/manifest.jsonl'));p.add_argument('--split',type=Path,default=Path('/data2/liuyang/proj_2/rstar-stam-pida/data/scan_split.json'));a=p.parse_args();run(a.calibration,a.profiles,a.out,a.manifest,a.split)
