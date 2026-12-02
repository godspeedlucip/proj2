"""Validation-only raw observed crop context experiment. No new data cache."""
from pathlib import Path
import argparse,json
import numpy as np,torch
from rstar_marvel.observed_data import DATA_ROOT,PARENT_ONLY_ROOT,SCHEMA,CORE,ObservedScan,ObservedBank,SCALE
from rstar_marvel.observed_refiner import ObservedMotionRefiner
from rstar_marvel.observed_inference import ObservedEnsemble
from rstar_marvel.observed_coarse import COARSE_SCHEMA,CoarseBank,CoarseObservedRefiner,sample_coarse_correction
from rstar_marvel.observed_aniso import ANISO_SCHEMA,ANISO_FACTOR,AnisoBank,predict_aniso_grid,sample_aniso_correction
from rstar_marvel.phase_data_v2 import gpu_sample,crop_regions,coordinates
from scripts.score_observed_coarse_combination import load_checkpoint
from scripts.cache_observed_parent import sha,check_provenance
from scripts.diagnose_observed_broad_ensemble import fit
from scripts.diagnose_observed_temporal_fusion import gain

@torch.no_grad()
def run(a):
    torch.set_num_threads(4);p=json.loads(a.provenance.read_text());check_provenance(p);sp=json.loads((DATA_ROOT/'scan_split.json').read_text())
    halos=[tuple(int(n) for n in x.split(',')) for x in a.halos]
    if not halos or len(set(halos))!=len(halos) or any(len(h)!=3 or min(h)<0 for h in halos):raise ValueError('Invalid context')
    mods=[];motion=[]
    for path in a.fine:
        m,q=load_checkpoint(path,SCHEMA,p,sp,ObservedMotionRefiner)
        if q['smoke'] or q['train_ids']!=sp['train']:raise ValueError('Non-formal fine')
        mods.append(m);motion.append(q['motion'])
    fine=ObservedEnsemble(mods,motion,a.fine_weights).eval();old,op=load_checkpoint(a.coarse,COARSE_SCHEMA,p,sp,CoarseObservedRefiner)
    if op['smoke'] or op['train_ids']!=sp['train']:raise ValueError('Non-formal coarse')
    am=[];aps=[]
    for path in a.aniso:
        ck=torch.load(path,map_location='cpu',weights_only=True);q=ck['protocol']
        if q.get('schema')!=ANISO_SCHEMA or q['factor']!=list(ANISO_FACTOR) or q['smoke'] or q['train_ids']!=sp['train'] or q['val_ids']!=sp['val'] or q['parent_sha256']!=p['checkpoint_sha256'] or q['calibration_sha256']!=p['calibration_sha256']:raise ValueError('Non-formal aniso')
        m=CoarseObservedRefiner(**q['model_options']).cuda().eval();m.load_state_dict(ck['model']);am.append(m);aps.append(q);del ck
    if len(am)!=len(a.aniso_weights) or min(a.aniso_weights)<0 or sum(a.aniso_weights)<=0:raise ValueError('Bad aniso weights')
    aw=np.array(a.aniso_weights)/sum(a.aniso_weights);k=len(halos)+2;rows=[]
    for cid in sp['val']:
        scan=ObservedScan(cid,'val',PARENT_ONLY_ROOT)
        if scan.report['parent_sha256']!=p['checkpoint_sha256'] or scan.report['calibration_sha256']!=p['calibration_sha256']:raise ValueError('Parent mismatch')
        bank=ObservedBank(a.banks/f'{cid}.h5',p);d=gpu_sample(CoarseBank(a.coarse_banks/f'{cid}.h5',p).load());parts=[]
        for j in range(0,len(scan.phases),2):
            ids=list(range(j,min(j+2,len(scan.phases))))
            with torch.autocast('cuda',dtype=torch.float16):q=old(d['parent'],d['sparse'],d['static'],ids,d['coords'])
            parts.append((q-d['parent'][ids]).float())
        od=torch.cat(parts);del d,parts
        d=AnisoBank(a.aniso_banks/f'{cid}.h5',p).load();d=gpu_sample({x:d[x] for x in ('parent','sparse','static','coords')});ad=None
        for m,q,w in zip(am,aps,aw):
            x=predict_aniso_grid(m,d,target_batch=q['targets'],core_z=q['core_z'],halo_z=q['halo_z'])*float(w)
            ad=x if ad is None else ad+x
        del d
        row=dict(case=cid,a=0.,b=[0.]*k,c=[[0.]*k for _ in range(k)],n=0)
        arrays=scan.full_arrays() if a.all_origins else None
        for o in (bank.origins if a.all_origins else bank.fixed):
            ref=None;cs=None;v=[]
            outer_halo=tuple(max(h[i] for h in halos) for i in range(3));outer,_=crop_regions(o,scan.shape,CORE,outer_halo)
            if arrays is None:raw=scan.read(o,core=CORE,halo=outer_halo)
            else:
                seq=(slice(None),*outer)
                raw={n:np.ascontiguousarray(arrays[n][seq]) for n in ('parent','sparse','valid')}
                raw.update(target=np.ascontiguousarray(arrays['target'][seq]/SCALE),static=np.ascontiguousarray(arrays['static'][outer]),coords=coordinates(outer,scan.shape),spacing=scan.spacing)
            for h in halos:
                inner,center=crop_regions(o,scan.shape,CORE,h)
                if any(x.start<y.start or x.stop>y.stop for x,y in zip(inner,outer)):raise ValueError('Non-nested context')
                sub=tuple(slice(x.start-y.start,x.stop-y.start) for x,y in zip(inner,outer))
                v0={n:np.ascontiguousarray(raw[n][(slice(None),*sub)]) for n in ('parent','sparse','target','valid','coords')}
                v0.update(static=np.ascontiguousarray(raw['static'][sub]),spacing=raw['spacing'],center=center,origin=o)
                s=gpu_sample(v0);cs=s['center'];p0=s['parent'][(slice(None),*cs)];gt=s['target'][(slice(None),*cs)];roi=s['valid'][(slice(None),*cs)].bool()
                if ref is None:ref=(p0.clone(),gt.clone(),roi.clone())
                elif not (torch.equal(p0,ref[0]) and torch.equal(gt,ref[1]) and torch.equal(roi,ref[2])):raise ValueError('Context changed scored core')
                chunks=[]
                for j in range(0,len(scan.phases),a.target_batch):
                    ids=list(range(j,min(j+a.target_batch,len(scan.phases))))
                    with torch.autocast('cuda',dtype=torch.float16):pred,_=fine(s['parent'],s['sparse'],s['static'],s['spacing'],ids,s['coords'])
                    chunks.append((pred[(slice(None),*cs)]-p0[ids]).float())
                v.append(torch.cat(chunks)[roi]*.02);del chunks,s,p0,gt,roi
            p0,gt,roi=ref;r=(p0-gt)[roi].float()*.02
            if not len(r):continue
            v.extend((sample_coarse_correction(od,o,p0.shape[-3:])[roi]*.02,sample_aniso_correction(ad,o,p0.shape[-3:])[roi]*.02))
            v=torch.stack(v);b=(v@r).double().tolist();c=(v@v.T).double().tolist();row['a']+=float(r.square().sum());row['n']+=len(r)
            for i in range(k):
                row['b'][i]+=b[i]
                for l in range(k):row['c'][i][l]+=c[i][l]
        rows.append(row);print('CONTEXT SCORE',cid,flush=True);del arrays
    init=np.array([a.fine_scale]+[0.]*(len(halos)-1)+[a.coarse_scale,a.aniso_scale]);groups=[list(range(len(halos))),[len(halos)],[len(halos)+1]]
    w=fit(rows,init,groups);base=gain(rows,init);loo=[]
    for i in range(len(rows)):
        t=fit(rows[:i]+rows[i+1:],init,groups);loo.append(float(gain([rows[i]],t)[0]))
    singles=[]
    for i in range(len(halos)):
        q=init.copy();q[0]=0;q[i]=a.fine_scale;singles.append(float(gain(rows,q).mean()))
    result={'scope':'validation_context_diagnostic_only','wide':a.all_origins,'halos':halos,'fine_sha256':[sha(x) for x in a.fine],'coarse_sha256':sha(a.coarse),'aniso_sha256':[sha(x) for x in a.aniso],'scales':w.tolist(),'gain_db':float(gain(rows,w).mean()),'incumbent_gain_db':float(base.mean()),'single_context_gain_db':singles,'loo_gain_db':float(np.mean(loo)),'loo_over_incumbent_db':float(np.mean(loo)-base.mean()),'rows':rows}
    a.out.write_text(json.dumps(result,indent=2));print({k:v for k,v in result.items() if k!='rows'},flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--provenance',type=Path,required=True);p.add_argument('--banks',type=Path,required=True);p.add_argument('--coarse-banks',type=Path,required=True);p.add_argument('--aniso-banks',type=Path,required=True);p.add_argument('--fine',type=Path,nargs='+',required=True);p.add_argument('--fine-weights',type=float,nargs='+',required=True);p.add_argument('--coarse',type=Path,required=True);p.add_argument('--aniso',type=Path,nargs='+',required=True);p.add_argument('--aniso-weights',type=float,nargs='+',required=True);p.add_argument('--fine-scale',type=float,required=True);p.add_argument('--coarse-scale',type=float,required=True);p.add_argument('--aniso-scale',type=float,required=True);p.add_argument('--halos',nargs='+',required=True);p.add_argument('--target-batch',type=int,default=5);p.add_argument('--all-origins',action='store_true');p.add_argument('--out',type=Path,required=True);run(p.parse_args())
