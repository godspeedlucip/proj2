"""Real train-crop transient smoke: verify stabilized residual gradients reach FE."""
import argparse
from pathlib import Path
import os
import torch
import yaml
from rstar4d.config import validate_train
from rstar4d.data.contracts import validate_manifest,snapshot
from rstar4d.data.sampling import PatchDataset
from rstar4d.models import model_from_checkpoint,attach_pida,forward_volume
from rstar4d.training.checkpoint import load_checkpoint
from rstar4d.training.trainer import make_optimizer
from rstar4d.training.losses import compute_loss
from rstar4d.training.prior_supervision import prior_supervision_loss
from rstar4d.utils.io import atomic_json,sha256
from rstar4d.utils.seed import seed_all


def smoke(parent_path,config_path,out,gpu):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=str(gpu) or not torch.cuda.is_available():raise RuntimeError('GPU visibility mismatch')
    cfg=validate_train(yaml.safe_load(config_path.read_text()),2);seed_all(cfg['seed'],cfg['deterministic'],cfg['threads'])
    ck=load_checkpoint(parent_path,False);manifest=Path(ck['manifest']);split=ck['split'];rows=validate_manifest(manifest,split,verified=manifest.with_name('verified_pairs.json'))
    if ck['data_snapshot']!=snapshot(rows,split) or cfg['pida_da']['version']!=7:raise ValueError('Data/config mismatch')
    train_rows=[r for r in rows if str(r['animal_id']) in split['train']]
    item=PatchDataset(train_rows,cfg,2,1,cfg['steps_per_epoch']['2'],balanced_cases=True)[0]
    x=item['input'][None].cuda();gt=item['target'][None].cuda();valid=item['valid'][None].cuda()
    m=model_from_checkpoint(ck);attach_pida(m,cfg['pida_da']);m.cuda().train();opt=make_optimizer(m,cfg,True)
    loss_cfg=dict(cfg['loss'],normalization_scale=cfg['normalization']['scale'],normalization_offset=cfg['normalization']['offset'])
    ref=m.pida_da.output_refiner;acts={};hist=[];handles=[]
    def hook(name):
        def seen(model,args,output):acts[name]=float(output.detach().float().square().mean().sqrt())
        return seen
    for key in ('common_net','phase_net'):
        handles.append(getattr(ref,key).up1.register_forward_hook(hook(key)))
    scaler=torch.cuda.amp.GradScaler(init_scale=1024.,enabled=cfg['amp']);effective=0;attempt=0
    try:
        while effective<3 and attempt<8:
            attempt+=1;opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',enabled=cfg['amp']):pred,aux=forward_volume(m,x,return_aux=True)
            part=prior_supervision_loss(aux,x[:,1:2],gt,valid,loss_cfg);loss=compute_loss(pred,gt,valid,2,loss_cfg)['total']+part['total']
            scaler.scale(loss).backward();scaler.unscale_(opt)
            grads={}
            for name,p in [('common_target_stem',ref.common_net.target_stem.conv1.weight),('common_prior_stem',ref.common_net.prior_stem.conv1.weight),('phase_stem',ref.phase_net.stem.conv1.weight)]:
                g=p.grad;grads[name]=0. if g is None else float(g.detach().float().square().mean().sqrt())
            scale=scaler.get_scale();scaler.step(opt);scaler.update();updated=scaler.get_scale()>=scale
            effective+=int(updated);hist.append({'attempt':attempt,'effective_updates':effective,'updated':updated,'activation_rms':dict(acts),'stem_grad_rms':grads,
                'common_pred_rms':float(part['common_pred_mse'].sqrt()),'phase_pred_rms':float(part['phase_pred_mse'].sqrt()),
                'common_loss':float(part['common_loss'].detach()),'phase_loss':float(part['phase_loss'].detach())})
    finally:
        for h in handles:h.remove()
    state=m.state_dict();frozen=all(torch.equal(v.cpu(),state[k].detach().cpu()) for k,v in ck['state_dict'].items())
    passed=effective==3 and frozen and all(max(r['stem_grad_rms'][name] for r in hist if r['updated'])>1e-8 for name in ('common_target_stem','common_prior_stem','phase_stem')) and all(v>.2 for v in hist[-1]['activation_rms'].values())
    atomic_json(out,{'scope':'three effective updates on one actual training crop; transient model, no formal run',
        'parent_sha256':sha256(parent_path),'config':str(config_path.resolve()),'case_id':item['case_id'],'origin':item['origin'].tolist(),
        'effective_updates':effective,'host_frozen':frozen,'initial_amp_scale':1024.,'history':hist,'passed':passed})
    if not passed:raise RuntimeError('Deep residual gradient verification failed')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,required=True);p.add_argument('--config',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--gpu',type=int,required=True);a=p.parse_args();smoke(a.parent,a.config,a.out,a.gpu)
