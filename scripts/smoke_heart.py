"""Short smoke training on actual T10/T11 scans with the bundled MP-Net and frozen host."""
import argparse,json
from pathlib import Path
import time
import torch
import numpy as np

from rstar_marvel.cache import CachedCase,_json
from rstar_marvel.checkpoint import save_motion, load_motion, restore_motion
from rstar_marvel.heart_data import build_bank
from rstar_marvel.host import load_parent
from rstar_marvel.official import independent_mpnet, InputProtocol
from rstar_marvel.train import train_step,losses
from rstar4d.utils.seed import seed_all

TRAIN=['round1_Control_1_7569_Heart_with_contrast_back','round2_Control_1_7569_Heart_with_contrast_back']
VAL=['round1_Stent_3_7550_Heart_with_contrast_back','round2_Stent_3_7550_Heart_with_contrast_back']
PARENT=Path('/data2/liuyang/proj_2/rstar-stam-pida/train/checkpoints/best.pt')


def main(root):
    root=Path(root);out=root/'smoke';out.mkdir(exist_ok=True)
    if torch.cuda.device_count()!=1:raise RuntimeError('Expected exactly one GPU')
    seed_all(2026,deterministic=False,threads=4)
    parent=load_parent(PARENT,device='cuda')
    adapter=independent_mpnet({},InputProtocol(.02,12.)).to('cuda')
    adapter.revision='114553c828b39c302907fde803c1f8a6f72fee9b'
    optimizer=torch.optim.Adam(adapter.parameters(),lr=1e-4)
    config={'final_loss':{'kind':'public_code','ssim_weight':.1,'normalization_scale':.02,'normalization_offset':0.},'smooth_weight':.001,'prior_weight':50.}
    report={'train':[],'validation':[],'parent_sha256':parent.provenance['sha256'],
            'model_parameters':sum(p.numel() for p in adapter.parameters()),'device':torch.cuda.get_device_name(0)}
    cases={}
    for case_id in TRAIN+VAL:
        source=root/'data'/'cases'/case_id
        cache=out/'patch_cache'/case_id
        build_bank(source/'paired.h5',source/'projections.h5',cache,patch_shape=(16,64,64),count=1,seed=2026,case_id=case_id)
        patch=cache/'patch_00';cases[case_id]=(CachedCase(patch),np.load(patch/'target.npy'),np.load(patch/'roi.npy'))
    for epoch,final_weight in [(1,0.),(2,1.)]:
        for cid in TRAIN:
            r=train_step(adapter,parent,*cases[cid],optimizer,audit=True,final_weight=final_weight,**config)
            report['train'].append({'epoch':epoch,'case_id':cid,'T':len(cases[cid][0].phases),**r})
            print('SMOKE TRAIN',json.dumps(report['train'][-1]),flush=True)
        with torch.no_grad():
            adapter.eval()
            for cid in VAL:
                value,metrics=losses(adapter,parent,*cases[cid],final_weight=final_weight,**config)
                if not torch.isfinite(value):raise RuntimeError('Nonfinite smoke validation')
                report['validation'].append({'epoch':epoch,'case_id':cid,'T':len(cases[cid][0].phases),'loss':float(value),**metrics})
                print('SMOKE VALIDATION',json.dumps(report['validation'][-1]),flush=True)
        path=out/f'epoch_{epoch:04d}.pt'
        save_motion(path,adapter,parent,optimizer,epoch=epoch,data_split={'train':TRAIN,'validation':VAL},run_protocol={'smoke':True})
        state=load_motion(path)
        if state['epoch']!=epoch:raise RuntimeError('Smoke checkpoint roundtrip failed')
        _json(out/'report.json',report)
    report['complete']=True;_json(out/'report.json',report)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root');main(p.parse_args().root)
