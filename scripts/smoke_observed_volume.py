"""One full validation-scan preflight for the no-PAR deployment path; never test."""
import argparse,json,time
from pathlib import Path
import torch
from validation.evaluate_calibrated import physical_psnr_metrics
from rstar_marvel.observed_data import DATA_ROOT,PARENT_ONLY_ROOT,SCHEMA,ObservedScan
from rstar_marvel.observed_refiner import ObservedMotionRefiner
from rstar_marvel.observed_inference import predict_observed_volume
from scripts.cache_observed_parent import _check_existing,check_provenance

def run(a):
    p=json.loads(a.provenance.read_text());check_provenance(p)
    val=json.loads((DATA_ROOT/'scan_split.json').read_text())['val']
    if a.case not in val:raise ValueError('Only validation preflight permitted')
    ck=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    proto=ck['protocol']
    if proto.get('schema')!=SCHEMA or ck['stage']!='joint' or proto['parent_sha256']!=p['checkpoint_sha256'] or proto['calibration_sha256']!=p['calibration_sha256']:
        raise ValueError('Wrong no-PAR model')
    _check_existing(PARENT_ONLY_ROOT,a.case,'val',p)
    torch.set_num_threads(4)
    model=ObservedMotionRefiner(**proto['model_options']).cuda().eval();model.load_state_dict(ck['model'])
    scan=ObservedScan(a.case,'val',PARENT_ONLY_ROOT);arrays=scan.full_arrays()
    baseline=physical_psnr_metrics(arrays['parent']*.02,arrays['target'],arrays['valid'],.05)
    start=time.monotonic();print('BASE',a.case,baseline['psnr_db'],flush=True)
    def progress(i,n):
        if i==1 or i%50==0 or i==n:print('TILE',i,n,'seconds',round(time.monotonic()-start,1),flush=True)
    result,stats=predict_observed_volume(model,{k:arrays[k] for k in ('parent','sparse','static')},scan.spacing,
         motion=proto['motion'],target_batch=a.target_batch,progress=progress)
    metric=physical_psnr_metrics(result*.02,arrays['target'],arrays['valid'],.05)
    data=dict(scope='one_validation_preflight_not_final',schema=SCHEMA,case=a.case,baseline=baseline,metrics=metric,
              delta_psnr_db=metric['psnr_db']-baseline['psnr_db'],stats=stats,seconds=time.monotonic()-start)
    a.out.write_text(json.dumps(data,indent=2));print(data,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--provenance',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--case',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--target-batch',type=int,default=4);run(p.parse_args())
