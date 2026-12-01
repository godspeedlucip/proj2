"""Fixed six-scan validation screen for original-window/fine/coarse residuals."""
import argparse,json,statistics
from pathlib import Path
import torch
from rstar_marvel.observed_data import DATA_ROOT,ObservedBank
from rstar_marvel.observed_time_windows import WINDOW_SCHEMA,TimeWindowBank,TimeWindowPARRefiner
from rstar_marvel.observed_coarse import COARSE_SCHEMA,COARSE_FACTOR,CoarseBank,CoarseObservedRefiner,sample_coarse_correction
from rstar_marvel.observed_calibration import choose_multi_residual_scales
from rstar_marvel.phase_data_v2 import gpu_sample
from scripts.train_observed_time_windows import INPUT,load_base,prepare_scan,batch,forward
from scripts.cache_observed_parent import sha

@torch.no_grad()
def run(a):
    torch.set_num_threads(4);p=json.loads(a.provenance.read_text());split=json.loads((DATA_ROOT/'scan_split.json').read_text());ck=torch.load(a.adapter_checkpoint,map_location='cpu',weights_only=True);op=ck['protocol']
    if op.get('schema')!=WINDOW_SCHEMA or op.get('partition')!='contiguous_acquisition_time_only' or op.get('input_contract')!=INPUT or op['parent_sha256']!=p['checkpoint_sha256'] or op['calibration_sha256']!=p['calibration_sha256'] or op['val_ids']!=split['val'] or not set(op['train_ids'])<=set(split['train']):raise ValueError('Wrong original-window candidate')
    independent=op.get('base_mode')=='parent'
    if independent:
        if op['base_checkpoints'] or op['base_weights']!='identity_parent':raise ValueError('Wrong parent adapter')
        weights=a.fine_weights
    else:
        if a.fine_weights is not None:raise ValueError('Frozen fine weights may not be overridden')
        weights=None if op['base_weights']=='equal' else op['base_weights']
    base,rec=load_base(a.base_checkpoints,p,split,weights=weights)
    if not independent and rec!=op['base_checkpoints']:raise ValueError('Wrong fine bases')
    model=TimeWindowPARRefiner(**op['model_options']).cuda().eval();model.load_state_dict(ck['model']);coarse=None
    if a.coarse_checkpoint:
        ck2=torch.load(a.coarse_checkpoint,map_location='cpu',weights_only=True);cp=ck2['protocol']
        if cp.get('schema')!=COARSE_SCHEMA or cp['factor']!=COARSE_FACTOR or cp['smoke'] or cp['train_ids']!=split['train'] or cp['val_ids']!=split['val'] or cp['parent_sha256']!=p['checkpoint_sha256'] or cp['calibration_sha256']!=p['calibration_sha256']:raise ValueError('Wrong full-data coarse model')
        coarse=CoarseObservedRefiner(**cp['model_options']).cuda().eval();coarse.load_state_dict(ck2['model'])
    k=3 if coarse is not None else 2;mom=[]
    for cid in split['val']:
        scan=ObservedBank(a.banks/f'{cid}.h5',p);win=TimeWindowBank(a.windows/f'{cid}.h5',scan,p);rows=prepare_scan(scan,win,base,op['base_target_batch'],op.get('base_residual_scale',1.))
        cv=None
        if coarse is not None:cv=gpu_sample(CoarseBank(a.coarse_banks/f'{cid}.h5',p).load())
        m=dict(case=cid,a=0.,b=[0.]*k,c=[[0.]*k for _ in range(k)],n=0)
        for j in range(0,len(scan.phases),a.target_batch):
            ids=list(range(j,min(j+a.target_batch,len(scan.phases))));cd=None
            if coarse is not None:
                with torch.autocast('cuda',dtype=torch.float16):co=coarse(cv['parent'],cv['sparse'],cv['static'],ids,cv['coords'])
                cd=co-cv['parent'][ids]
            for origin,row in zip(scan.fixed,rows):
                d=batch(row,ids);roi=d['valid'].bool();e=(d['parent'][ids]-d['target'])[roi]*.02
                if not len(e):continue
                fine_base=d['base'];adapter_base=d['parent'][ids] if independent else fine_base
                d['base']=adapter_base
                with torch.autocast('cuda',dtype=torch.float16):pred=forward(model,d,ids)
                corrections=[(fine_base-d['parent'][ids])[roi]*.02,(pred-adapter_base)[roi]*.02]
                if cd is not None:corrections.append(sample_coarse_correction(cd,origin,d['base'].shape[-3:])[roi]*.02)
                z=torch.stack(corrections);b=(z@e).double().tolist();c=(z@z.T).double().tolist();m['a']+=float(e.square().sum());m['n']+=len(e)
                for ii in range(k):
                    m['b'][ii]+=b[ii]
                    for jj in range(k):m['c'][ii][jj]+=c[ii][jj]
        mom.append(m);print('SCORED WINDOW COMBINATION',cid,flush=True)
    out=dict(scope='fixed_validation_screen_no_test',schema=WINDOW_SCHEMA,adapter_sha256=sha(a.adapter_checkpoint),adapter_base_mode='parent' if independent else 'ensemble',base=rec,base_weights=list(base.weights),coarse_sha256=None if coarse is None else sha(a.coarse_checkpoint),components=['fine','window']+(['coarse'] if coarse is not None else []),result=choose_multi_residual_scales(mom),rows=mom);a.out.write_text(json.dumps(out,indent=2));print(out['result'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--provenance',type=Path,required=True);p.add_argument('--banks',type=Path,required=True);p.add_argument('--windows',type=Path,required=True);p.add_argument('--base-checkpoints',type=Path,nargs='+',required=True);p.add_argument('--fine-weights',type=float,nargs='+');p.add_argument('--adapter-checkpoint',type=Path,required=True);p.add_argument('--coarse-banks',type=Path);p.add_argument('--coarse-checkpoint',type=Path);p.add_argument('--target-batch',type=int,default=3);p.add_argument('--out',type=Path,required=True);run(p.parse_args())
