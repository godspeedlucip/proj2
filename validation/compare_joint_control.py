"""Verify real matched PIDA/no-PIDA joint epochs before interpreting PSNR."""
import argparse
from pathlib import Path
from rstar4d.training.checkpoint import load_checkpoint
from rstar4d.utils.io import atomic_json,read_json,read_jsonl,sha256


def compare(candidate,control,out):
    a={r['epoch']:r for r in read_jsonl(candidate/'train.jsonl') if r['event']=='epoch'};b={r['epoch']:r for r in read_jsonl(control/'train.jsonl') if r['event']=='epoch'}
    common=sorted(set(a)&set(b))
    if not common:raise ValueError('No completed common joint epoch')
    cp=candidate/'checkpoints/epochs'/f'epoch_{common[-1]:04d}.pt';bp=control/'checkpoints/epochs'/f'epoch_{common[-1]:04d}.pt'
    cc=load_checkpoint(cp,False);bc=load_checkpoint(bp,False)
    if cc['parent_checkpoint_sha256']!=bc['parent_checkpoint_sha256'] or cc['data_snapshot']!=bc['data_snapshot'] or read_json(candidate/'validation_samples.json')!=read_json(control/'validation_samples.json'):
        raise ValueError('Host, data, or fixed validation samples are not matched')
    if not cc['pida_da']['enabled'] or bc['pida_da']!={'enabled':False}:raise ValueError('Wrong architecture comparison')
    rows=[]
    for epoch in common:
        p,q=a[epoch],b[epoch]
        if p['sample_sequence_sha256']!=q['sample_sequence_sha256']:raise ValueError(f'Epoch {epoch} training draw sequence differs')
        for name in ('stam','backbone'):
            if abs(p['group_lrs'][name]-q['group_lrs'][name])>1e-12:raise ValueError(f'Epoch {epoch} host LR differs')
        rows.append({'epoch':epoch,'pida_psnr_db':p['validation_psnr_db'],'control_psnr_db':q['validation_psnr_db'],
            'paired_delta_db':p['validation_psnr_db']-q['validation_psnr_db'],'sample_sequence_sha256':p['sample_sequence_sha256'],
            'host_lrs':{k:p['group_lrs'][k] for k in ('stam','backbone')},'pida_effective_updates':p['optimizer_updates'],'control_effective_updates':q['optimizer_updates'],
            'pida_amp_overflows':p['amp_overflows'],'control_amp_overflows':q['amp_overflows']})
    if not rows:raise ValueError('No completed common joint epoch')
    atomic_json(out,{'scope':'same fixed validation crops, not full-volume test; PIDA warmup then matched joint training',
        'parent_sha256':cc['parent_checkpoint_sha256'],'candidate_checkpoint_sha256':sha256(cp),
        'control_checkpoint_sha256':sha256(bp),'matched_epochs':rows})
    print(rows,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--candidate',type=Path,required=True);p.add_argument('--control',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();compare(a.candidate,a.control,a.out)
