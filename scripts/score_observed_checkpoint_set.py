"""Cheap validation-only checkpoint/ensemble/strength screening on all fixed crops."""
from pathlib import Path
import argparse,json,statistics
import torch
from rstar_marvel.observed_data import DATA_ROOT,SCHEMA,ObservedBank
from rstar_marvel.observed_refiner import ObservedMotionRefiner
from rstar_marvel.phase_data_v2 import gpu_sample,fixed_target_roi
from rstar_marvel.observed_calibration import choose_validation_scale,psnr_at_scale,choose_ensemble_coefficients
from scripts.cache_observed_parent import sha

@torch.no_grad()
def run(a):
    p=json.loads(a.provenance.read_text())
    split=json.loads((DATA_ROOT/'scan_split.json').read_text())
    models=[];motion=[]
    for path in a.checkpoints:
        ck=torch.load(path,map_location='cpu',weights_only=True);proto=ck['protocol']
        if proto.get('schema')!=SCHEMA or ck['stage']!='joint' or proto['parent_sha256']!=p['checkpoint_sha256'] or proto['calibration_sha256']!=p['calibration_sha256']:
            raise ValueError('Wrong no-PAR candidate')
        m=ObservedMotionRefiner(**proto['model_options']).cuda().eval();m.load_state_dict(ck['model'])
        models.append(m);motion.append(proto['motion'])
    names=[str(x) for x in a.checkpoints]+(['mean_ensemble'] if len(models)>1 else [])
    rows={name:[] for name in names};flips=((),(-1,),(-2,),(-2,-1)) if a.tta_xy else ((),);covariances=[]
    torch.set_num_threads(4)
    for c in split['val']:
        bank=ObservedBank(a.banks/f'{c}.h5',p)
        nmodels=len(models);cov=dict(case=c,a=0.,b=[0.]*nmodels,c=[[0.]*nmodels for _ in models],n=0)
        for name in names:rows[name].append(dict(case=c,a=0.,b=0.,c=0.,n=0))
        for origin in bank.fixed:
            s=gpu_sample(bank.resident(origin))
            t=len(bank.phases)
            for j in range(0,t,a.target_batch):
                ids=list(range(j,min(j+a.target_batch,t)));roi=torch.stack([fixed_target_roi(s,i) for i in ids])
                if not roi.any():continue
                base=s['parent'][ids];diff=(base-s['target'][ids])[roi].float()*.02
                preds=[]
                for m,flag in zip(models,motion):
                    delta=torch.zeros_like(base)
                    for dims in flips:
                        f=(lambda x:x.flip(dims)) if dims else (lambda x:x)
                        with torch.autocast('cuda',dtype=torch.float16):
                            pred,_=m(f(s['parent']),f(s['sparse']),f(s['static']),s['spacing'],ids,f(s['coords']),motion=flag)
                        delta+=(f(pred)-base).float()/len(flips)
                    preds.append(delta[roi]*.02)
                if 2<=nmodels<=4:
                    stack=torch.stack(preds);bc=(stack@diff).double().tolist();gram=(stack@stack.T).double().tolist()
                    cov['a']+=float(diff.square().sum());cov['n']+=len(diff)
                    for i in range(nmodels):
                        cov['b'][i]+=bc[i]
                        for q in range(nmodels):cov['c'][i][q]+=gram[i][q]
                if len(preds)>1:preds.append(torch.stack(preds).mean(0))
                for name,d in zip(names,preds):
                    r=rows[name][-1];r['a']+=float(diff.square().sum());r['b']+=float((d*diff).sum());r['c']+=float(d.square().sum());r['n']+=len(diff)
        print('SCORED',c,flush=True)
        if 2<=nmodels<=4:covariances.append(cov)
    results={}
    for name in names:
        rs=rows[name];choice=choose_validation_scale(rs,candidates=(.5,.75,1.,1.15,1.25,1.5,1.75,2.))
        choice['unscaled_delta_db']=statistics.mean(psnr_at_scale(m,1)-psnr_at_scale(m,0) for m in rs)
        choice['rows']=rs;results[name]=choice
        print(name,{k:v for k,v in choice.items() if k!='rows'},flush=True)
    if covariances:
        weighted=choose_ensemble_coefficients(covariances);weighted['rows']=covariances;results['weighted_ensemble']=weighted
        print('weighted_ensemble',{k:v for k,v in weighted.items() if k!='rows'},flush=True)
    a.out.write_text(json.dumps(dict(scope='fixed_val_screening_only_no_test',schema=SCHEMA,tta_xy=a.tta_xy,
                         checkpoint_sha256=[sha(x) for x in a.checkpoints],results=results),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--provenance',type=Path,required=True);p.add_argument('--banks',type=Path,required=True)
    p.add_argument('--checkpoints',type=Path,nargs='+',required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--target-batch',type=int,default=4);p.add_argument('--tta-xy',action='store_true');run(p.parse_args())
