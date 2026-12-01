"""Read-only native residual activation/gradient diagnostic on a real training crop."""
import argparse
from pathlib import Path
import os
import torch
from rstar4d.data.contracts import validate_manifest,snapshot
from rstar4d.data.sampling import PatchDataset
from rstar4d.models import model_from_checkpoint,forward_volume
from rstar4d.training.checkpoint import load_checkpoint
from rstar4d.training.trainer import make_optimizer
from rstar4d.training.native_residual_supervision import residual_supervision
from rstar4d.utils.io import atomic_json,sha256


def inspect(checkpoint,out,gpu):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=str(gpu) or not torch.cuda.is_available():raise RuntimeError('GPU visibility mismatch')
    torch.set_num_threads(4);ck=load_checkpoint(checkpoint,False);cfg=ck['config'];manifest=Path(ck['manifest']);split=ck['split']
    if ck['pida_da']['version']!=6:raise ValueError('Expected v6')
    rows=validate_manifest(manifest,split,verified=manifest.with_name('verified_pairs.json'))
    if ck['data_snapshot']!=snapshot(rows,split):raise ValueError('Data changed')
    train_rows=[r for r in rows if str(r['animal_id']) in split['train']]
    item=PatchDataset(train_rows,cfg,2,1,cfg['steps_per_epoch']['2'],balanced_cases=True)[0]
    x=item['input'][None].cuda();gt=item['target'][None].cuda();valid=item['valid'][None].cuda()
    model=model_from_checkpoint(ck).cuda().train();opt=make_optimizer(model,cfg,True);ref=model.pida_da.output_refiner
    acts={};hooks=[]
    def hook(name):
        def seen(m,inp,out):
            v=out.detach().float();acts[name]={'rms':float(v.square().mean().sqrt()),'std':float(v.std(unbiased=False)),
                'abs_mean':float(v.abs().mean()),'shape':list(v.shape)}
        return seen
    for branch in ('common_net','phase_net'):
        module=getattr(ref,branch)
        for name,sub in module.named_modules():
            if name in ('target_stem','prior_stem','stem','up2','up1','head') or (name.startswith(('target_down.','prior_down.','downs.','fusion.')) and name.count('.')==1):
                hooks.append(sub.register_forward_hook(hook(branch+'.'+name)))
    try:
        with torch.autocast('cuda',enabled=cfg['amp']):out_pred,aux=forward_volume(model,x,return_aux=True)
        part=residual_supervision(aux,gt,valid);loss=part['common_loss']+part['phase_loss'];scaler=torch.cuda.amp.GradScaler(init_scale=1024.,enabled=cfg['amp'])
        scaler.scale(loss).backward();scaler.unscale_(opt)
    finally:
        for h in hooks:h.remove()
    grad={}
    for name,p in model.named_parameters():
        if 'output_refiner.common_net' not in name and 'output_refiner.phase_net' not in name:continue
        if p.grad is None:grad[name]={'gradient':None};continue
        g=p.grad.detach().float();grad[name]={'grad_rms':float(g.square().mean().sqrt()),'param_rms':float(p.detach().float().square().mean().sqrt()),
            'nonzero_fraction':float((g!=0).float().mean()),'finite':bool(torch.isfinite(g).all())}
    result={'scope':'one real train crop, gradients only, no optimizer update','checkpoint_sha256':sha256(checkpoint),'case_id':item['case_id'],
        'origin':item['origin'].tolist(),'losses':{k:float(v.detach()) for k,v in part.items()},'activations':acts,'gradients':grad}
    out.parent.mkdir(parents=True,exist_ok=True);atomic_json(out,result)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--gpu',type=int,required=True);a=p.parse_args();inspect(a.checkpoint,a.out,a.gpu)
