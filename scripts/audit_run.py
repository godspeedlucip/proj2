"""Independent final audit for the completed heart_main RSTAR-MARVEL run."""
from __future__ import annotations
import argparse,csv,json,math,random,statistics,os
from collections import Counter
from pathlib import Path
import numpy as np
from rstar_marvel.host import sha256
from rstar_marvel.checkpoint import load_motion


def read(p):return json.loads(Path(p).read_text())


def main(root):
    root=Path(root);run=root/'train';status=read(run/'status.json');n=status['completed_epoch']
    if not status['complete'] or not status['converged'] or status['stopped_at_limit']:
        raise ValueError('Trainer did not finish by its convergence rule')
    cfg=read(root/'configs/heart_main_gt_direct.json');settings=cfg['training'];seed=settings['seed'];horizon=sum(r['epochs'] for r in settings['schedule'])
    data=root/'data';original=read('/data2/liuyang/proj_2/rstar/data/heart_main_v1/scan_split.json');split=read(data/'scan_split.json')
    assert split==original
    inv=read(data/'inventory.json');projs=read(data/'projection_manifest.json');rows={r['case_id']:r for r in inv['cases']};pr={r['case_id']:r for r in projs}
    assert len(rows)==len(pr)==63 and set(rows)==set(pr)==set(c for v in split.values() for c in v)
    assert inv['scan_counts']=={'train':44,'val':6,'test':13} and inv['phase_counts']=={'train':448,'val':61,'test':131}
    owner={cid:k for k,cids in split.items() for cid in cids};parent_hash=sha256(cfg['parent'])
    for cid,r in rows.items():
        assert r['split']==pr[cid]['split']==owner[cid]
        p=Path(r['paired_h5']);q=Path(pr[cid]['path']);assert p.is_file() and q.is_file()
        assert p.is_relative_to(root) and q.is_relative_to(root)
        st=q.stat();assert pr[cid]['stat']==[st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns]
        assert len(r['phase_labels']) in (10,11) and len(r['windows'])==len(r['phase_labels'])
        assert all(w['status']=='ok' and len(w['groups'])==12 for w in r['windows'])
    bank_root=data/'patch_cache';bank_ids={p.name for p in bank_root.iterdir() if (p/'bank.json').is_file()};assert bank_ids==set(split['train']+split['val'])
    patches={};max_prior=0.;max_par=0.;phase_patches=0;cache_arrays=0
    for num,cid in enumerate(sorted(bank_ids),1):
        directory=bank_root/cid;bank=read(directory/'bank.json');labels=rows[cid]['phase_labels'];assert bank['phases']==labels and bank['recipe']['count']==4
        patches[cid]=bank['patches'];assert len(patches[cid])==4
        for idx,item in enumerate(patches[cid]):
            p=directory/f'patch_{idx:02d}';m=read(p/'cache.json');assert m['case_id']==cid and m['patch_index']==idx and m['phases']==labels and m['origin_zyx']==item['origin_zyx']
            shape=tuple(m['grid']['shape']);assert shape==(16,64,64)
            for name,expected,dtype in [('full_fdk.npy',shape,np.float32),('sparse_fdk.npy',(len(labels),*shape),np.float32),('target.npy',(len(labels),*shape),np.float32),('roi.npy',(len(labels),*shape),np.bool_)]:
                a=np.load(p/name,mmap_mode='r',allow_pickle=False);assert a.shape==expected and a.dtype==dtype;cache_arrays+=1
            error=item['prior_error'];assert error['relative_l2']<=.01 or error['max_absolute']<=1e-5;max_prior=max(max_prior,error['relative_l2'])
            for phase in labels:
                d=p/f'phase_{phase:02d}';mphase=read(d/'metadata.json');error=mphase['short_sum_error'];assert error['relative_l2']<=.001 or error['max_absolute']<=1e-5
                max_par=max(max_par,error['relative_l2']);phase_patches+=1
                for name,expected in [('short_fdk.npy',shape),('short_contributions.npy',(12,*shape)),('full_contributions.npy',(12,*shape))]:
                    a=np.load(d/name,mmap_mode='r',allow_pickle=False);assert a.shape==expected and a.dtype==np.float32;cache_arrays+=1
        if num%10==0:print('Audited complete PAR banks',num,flush=True)
    epochs=[];selections=set();val_selections=set();train_seen=set();val_seen=set();total_updates=0
    archives=sorted((run/'checkpoints').glob('epoch_*.pt'))
    assert [int(p.stem.split('_')[-1]) for p in archives]==list(range(1,n+1))
    for ep in range(1,n+1):
        e=read(run/f'epoch_{ep:04d}.json');assert e['epoch']==ep and e['stage']==(1 if ep<=10 else 2)
        expected=random.Random(f'{seed}:{ep}:train').sample(split['train'],math.ceil(.1*len(split['train'])))
        valid_expected=random.Random(f'{seed}:{ep}:validation').sample(split['val'],math.ceil(.1*len(split['val'])))
        assert e['train_scan_ids']==expected and e['validation_scan_ids']==valid_expected
        assert len(set(expected))==5 and len(valid_expected)==1
        counts=Counter(v['case_id'] for v in e['updates']);assert counts=={cid:2 for cid in expected}
        vcounts=Counter(v['case_id'] for v in e['validation_cases']);assert vcounts=={cid:2 for cid in valid_expected}
        for records in (e['updates'],e['validation_cases']):
            for row in records:
                cid=row['case_id'];idx=row['patch_index'];assert 0<=idx<4 and row['origin_zyx']==patches[cid][idx]['origin_zyx'] and math.isfinite(row['loss'])
            assert len({(row['case_id'],row['patch_index']) for row in records})==len(records)
        assert all(v['parameters_with_gradients']==126 for v in e['updates'])
        lr=settings['learning_rate']*(1-(ep-1)/horizon)**settings['poly_exponent'];assert math.isclose(e['learning_rate'],lr,rel_tol=1e-12)
        assert math.isclose(e['train_loss'],statistics.mean(v['loss'] for v in e['updates']),rel_tol=1e-12)
        assert math.isclose(e['validation_loss'],statistics.mean(v['loss'] for v in e['validation_cases']),rel_tol=1e-12)
        selections.add(tuple(sorted(expected)));val_selections.add(tuple(valid_expected));train_seen.update(expected);val_seen.update(valid_expected);total_updates+=len(e['updates']);epochs.append(e)
    assert train_seen==set(split['train']) and val_seen==set(split['val']) and len(selections)>1 and len(val_selections)==6
    last=epochs[-1];assert last['epoch']==n and status['train_loss']==last['train_loss'] and status['validation_loss']==last['validation_loss']
    joint=[r for r in epochs if r['stage']==2];criteria=settings['convergence'];window=criteria['window'];assert len(joint)>=max(criteria['minimum'],3*window)
    recent=joint[-3*window:];convergence={}
    for key in ('train_loss','validation_loss'):
        means=[statistics.mean(r[key] for r in recent[i:i+window]) for i in range(0,3*window,window)]
        relative=(max(means)-min(means))/max(abs(statistics.mean(means)),1e-12);assert relative<=criteria['relative']
        convergence[key]={'window_means':means,'relative_range':relative}
    # Every archive is actually deserialized (not only a filename/count check).
    for ep,path in enumerate(archives,1):
        c=load_motion(path);assert c['epoch']==ep and c['parent_sha256']==parent_hash and len(c['motion'])==126 and len(c['optimizer']['state'])==126
        for k,old in [('train','train'),('validation','val'),('test','test')]:assert [r['case_id'] for r in c['data_split'][k]]==split[old]
        assert c['motion_identity']['revision']==cfg['motion']['revision']
        assert math.isclose(c['optimizer']['param_groups'][0]['lr'],epochs[ep-1]['learning_rate'],rel_tol=1e-12)
        del c
        if ep%50==0 or ep==n:print('Verified readable checkpoint',ep,'/',n,flush=True)
    assert os.path.samefile(run/'last.pt',archives[-1]);best=read(run/'best.json');assert best['epoch']>10 and math.isclose(best['validation_loss'],min(e['validation_loss'] for e in joint),rel_tol=1e-12)
    assert os.path.samefile(run/'best.pt',run/'checkpoints'/f"epoch_{best['epoch']:04d}.pt")
    cancelled=read(root/'test_metrics/cancelled.json');assert cancelled['cancelled_by_user'] is True
    audit={'complete':True,'converged':True,'completed_epoch':n,'joint_epochs':len(joint),'last_train_loss':last['train_loss'],
           'last_validation_loss':last['validation_loss'],'last_learning_rate':last['learning_rate'],'convergence_criteria':criteria,
           'convergence_windows':[[recent[i]['epoch'],recent[i+window-1]['epoch']] for i in range(0,3*window,window)],
           'convergence':convergence,'best_random_validation_epoch':best['epoch'],'best_random_validation_loss':best['validation_loss'],
           'source':inv['source'],'scan_counts':inv['scan_counts'],'phase_counts':inv['phase_counts'],'par_banks':len(bank_ids),
           'par_patches':sum(map(len,patches.values())),'par_phase_patches':phase_patches,'checked_cache_arrays':cache_arrays,
           'max_cache_prior_relative_l2':max_prior,'max_cache_par_relative_l2':max_par,'train_scan_count_per_epoch':5,'validation_scan_count_per_epoch':1,
           'distinct_training_selections':len(selections),'distinct_validation_scans':len(val_selections),'total_optimizer_updates':total_updates,
           'readable_epoch_checkpoints':len(archives),'checkpoint_bytes':sum(p.stat().st_size for p in archives),
           'frozen_parent_sha256':parent_hash,'test_evaluation_cancelled':True}
    tmp=run/'convergence_audit.json.tmp';tmp.write_text(json.dumps(audit,indent=2,allow_nan=False));tmp.replace(run/'convergence_audit.json')
    with (run/'loss_history.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['epoch','stage','train_loss','validation_loss','learning_rate']);w.writeheader()
        for e in epochs:w.writerow({k:e[k] for k in w.fieldnames})
    print(json.dumps(audit,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root');main(p.parse_args().root)
