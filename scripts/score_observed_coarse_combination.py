"""Fixed-validation screening of observed fine motion and coarse residual heads."""
import argparse,json,statistics
from pathlib import Path
import torch
from rstar_marvel.observed_data import DATA_ROOT,SCHEMA,ObservedBank
from rstar_marvel.observed_coarse import COARSE_SCHEMA,COARSE_FACTOR,CoarseBank,CoarseObservedRefiner,sample_coarse_correction
from rstar_marvel.observed_refiner import ObservedMotionRefiner
from rstar_marvel.observed_inference import ObservedEnsemble
from rstar_marvel.observed_calibration import choose_joint_validation_scale,joint_psnr_at_scale
from rstar_marvel.phase_data_v2 import gpu_sample,fixed_target_roi
from scripts.cache_observed_parent import sha

def load_checkpoint(path,schema,p,split,cls):
    ck=torch.load(path,map_location='cpu',weights_only=True);proto=ck['protocol']
    if proto.get('schema')!=schema or proto['parent_sha256']!=p['checkpoint_sha256'] or proto['calibration_sha256']!=p['calibration_sha256'] or not set(proto['train_ids'])<=set(split['train']) or proto['val_ids']!=split['val']:raise ValueError('Invalid no-PAR checkpoint')
    m=cls(**proto['model_options']).cuda().eval();m.load_state_dict(ck['model']);return m,proto

@torch.no_grad()
def run(a):
    torch.set_num_threads(4)
    if not torch.cuda.is_available():raise RuntimeError('CUDA needed')
    p=json.loads(a.provenance.read_text());split=json.loads((DATA_ROOT/'scan_split.json').read_text())
    paths=[a.fine_checkpoint,*a.fine_ensemble_checkpoint];fine_models=[];fine_protocols=[]
    for path in paths:
        f,q=load_checkpoint(path,SCHEMA,p,split,ObservedMotionRefiner);fine_models.append(f);fine_protocols.append(q)
    fp=fine_protocols[0];fine=fine_models[0] if len(paths)==1 else ObservedEnsemble(fine_models,[q['motion'] for q in fine_protocols],a.fine_weights).eval()
    coarse,cp=load_checkpoint(a.coarse_checkpoint,COARSE_SCHEMA,p,split,CoarseObservedRefiner)
    if cp['factor']!=COARSE_FACTOR:raise ValueError('Coarse factor mismatch')
    rows=[]
    for cid in split['val']:
        bank=ObservedBank(a.banks/f'{cid}.h5',p);cb=CoarseBank(a.coarse_banks/f'{cid}.h5',p)
        if bank.split!='val' or cb.meta['split']!='val':raise ValueError('Only validation allowed')
        data=gpu_sample(cb.load());bank.preload(bank.fixed);row={k:0. for k in 'abcdef'};row.update(case=cid,n=0)
        for j in range(0,len(bank.phases),a.target_batch):
            ids=list(range(j,min(j+a.target_batch,len(bank.phases))))
            with torch.autocast('cuda',dtype=torch.float16):q=coarse(data['parent'],data['sparse'],data['static'],ids,data['coords'])
            cd=q-data['parent'][ids]
            for origin in bank.fixed:
                s=gpu_sample(bank.resident(origin));cs=s['center'];seq=(ids,*cs)
                with torch.autocast('cuda',dtype=torch.float16):pred,_=fine(s['parent'],s['sparse'],s['static'],s['spacing'],ids,s['coords'],motion=fp['motion'])
                base=s['parent'][seq];gt=s['target'][seq];roi=s['valid'][seq].bool()
                if not roi.any():continue
                r=(base-gt)[roi]*.02;x=(pred[(slice(None),*cs)]-base)[roi]*.02;y=sample_coarse_correction(cd,origin,base.shape[-3:])[roi]*.02
                row['a']+=float(r.square().sum());row['b']+=float((r*x).sum());row['c']+=float(x.square().sum());row['d']+=float((r*y).sum());row['e']+=float(y.square().sum());row['f']+=float((x*y).sum());row['n']+=int(roi.sum())
        rows.append(row);print('SCORED COMBINATION',cid,flush=True)
    r=choose_joint_validation_scale(rows);base=r['baseline_psnr_db'];r.update(fine_only_gain=statistics.mean(joint_psnr_at_scale(x,1,0) for x in rows)-base,coarse_only_gain=statistics.mean(joint_psnr_at_scale(x,0,1) for x in rows)-base)
    result=dict(scope='fixed_val_combination_screening_only_no_test',schema=SCHEMA,coarse_schema=COARSE_SCHEMA,fine_sha256=[sha(x) for x in paths],fine_weights=list(fine.weights) if len(paths)>1 else [1.],coarse_sha256=sha(a.coarse_checkpoint),fine_smoke=any(q['smoke'] for q in fine_protocols),coarse_smoke=cp['smoke'],result=r,rows=rows)
    a.out.write_text(json.dumps(result,indent=2));print({k:v for k,v in r.items() if k!='candidates'},flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--provenance',type=Path,required=True);p.add_argument('--banks',type=Path,required=True);p.add_argument('--coarse-banks',type=Path,required=True);p.add_argument('--fine-checkpoint',type=Path,required=True);p.add_argument('--fine-ensemble-checkpoint',type=Path,action='append',default=[]);p.add_argument('--fine-weights',type=float,nargs='+');p.add_argument('--coarse-checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--target-batch',type=int,default=3);run(p.parse_args())
