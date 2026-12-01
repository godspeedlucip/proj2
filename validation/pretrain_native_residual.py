"""Isolated direct residual curriculum on the unchanged frozen RSTAR+STAM host.

Train only V7's native common and phase residual networks from observable
images, without the difficult multi-reference DA/gate objective. This is an
experimental pretraining stage, not a claim of the full PIDA architecture.
The two learned branch state dictionaries are directly compatible with V7.
"""
import argparse
from collections import defaultdict
import copy
from datetime import datetime
import fcntl
import os
from pathlib import Path
import time
import torch
from torch import nn
import yaml
from rstar4d.config import validate_train
from rstar4d.data.contracts import validate_manifest,snapshot
from rstar4d.data.sampling import PatchDataset
from rstar4d.models import model_from_checkpoint,forward_volume
from rstar4d.models.pida_multiref_v5 import neighbor_states
from rstar4d.models.pida_native_residual_v7 import NormalizedDualCommonUNet,NormalizedNativeResidualUNet
from rstar4d.training.checkpoint import load_checkpoint,atomic_save,checkpoint_alias
from rstar4d.training.native_residual_supervision import residual_supervision
from rstar4d.training.trainer import _loader,reconstruction_statistics
from rstar4d.utils.io import atomic_json,append_jsonl,canonical_hash,sha256,code_fingerprint
from rstar4d.utils.seed import seed_all,rng_state,restore_rng


class RawNativeResidual(nn.Module):
    """Exactly V7's two native FE/FA residual nets with raw-reference inputs."""
    def __init__(self):
        super().__init__();self.hidden=16;self.common_net=NormalizedDualCommonUNet(4,21);self.phase_net=NormalizedNativeResidualUNet(30)
        # Preserve initial behavior if these weights are later inserted into
        # V7 with nonzero learned DA context and confidence channels.
        with torch.no_grad():
            for layer in (self.common_net.prior_stem.conv1,self.common_net.prior_stem.skip[0]):layer.weight[:,3:].zero_()
            for layer in (self.phase_net.stem.conv1,self.phase_net.stem.skip[0]):
                layer.weight[:,:16].zero_();layer.weight[:,22:26].zero_()  # absent gates

    def forward(self,source,base):
        if source.ndim!=6 or source.shape[1]!=2 or base.shape!=(source.shape[0],1,*source.shape[2:]):raise ValueError('Invalid paired residual shape')
        b,_,t,z,y,x=base.shape;pre=base.float()
        def stats(v):return v.float().mean(2),(v.float().var(2,unbiased=False)+1e-6).sqrt()
        mean,std=stats(pre);fdk_mean,fdk_std=stats(source[:,:1]);prior_mean,prior_std=stats(source[:,1:2]);dtype=base.dtype
        common_target=torch.cat((mean,std,fdk_mean,fdk_std),1).to(dtype)
        common_prior=torch.cat((source[:,1,:1],prior_mean,prior_std,pre.new_zeros(b,18,z,y,x)),1).to(dtype)
        common=self.common_net(common_target,common_prior)
        def repeat(v):return v.unsqueeze(2).expand(-1,-1,t,-1,-1,-1)
        shared=repeat(common);prev,nxt=neighbor_states(pre);raw_refs=torch.cat((source[:,1:2],prev,nxt),1)
        g=pre.new_zeros(b,self.hidden,t,z,y,x);gates=pre.new_zeros(b,4,t,z,y,x)
        phase_input=torch.cat((g,pre,source,raw_refs,gates,repeat(mean),shared,pre-repeat(mean),source[:,:1]-repeat(fdk_mean)),1).to(dtype)
        raw=self.phase_net(phase_input.permute(0,2,1,3,4,5).reshape(b*t,30,z,y,x)).reshape(b,t,1,z,y,x).permute(0,2,1,3,4,5)
        phase=raw-raw.mean(2,keepdim=True)
        return (pre+shared+phase).to(dtype),{'pre_residual':pre,'common_residual':shared,'phase_residual':phase}


def _loss(pred,aux,target,valid):
    with torch.autocast(device_type=target.device.type,enabled=False):
        e=(pred.float()-target.float())[valid];part=residual_supervision(aux,target,valid)
        total=6*e.square().mean()+.5*e.abs().mean()+2*part['common_loss']+part['phase_loss']
        return total,{'mse':float(e.square().mean().detach()),**{k:float(v.detach()) for k,v in part.items()}}


@torch.no_grad()
def _evaluate(host,net,batches,cfg):
    host.eval();net.eval();cases=defaultdict(lambda:{'sse':0.,'count':0});baseline=defaultdict(lambda:{'sse':0.,'count':0})
    for item in batches:
        x=item['input'].cuda();gt=item['target'].cuda();valid=item['valid'].cuda();cid=item['case_id'][0]
        with torch.autocast('cuda',enabled=cfg['amp']):base=forward_volume(host,x);pred,_=net(x,base)
        for model,p in ((cases,pred),(baseline,base)):
            delta=(p.float()-gt)[valid];model[cid]['sse']+=float(delta.square().sum());model[cid]['count']+=int(valid.sum())
    physical_peak=cfg['loss']['window'][1]-cfg['loss']['window'][0];scale=cfg['normalization']['scale']
    a=reconstruction_statistics(cases,physical_peak,scale);b=reconstruction_statistics(baseline,physical_peak,scale)
    return {'validation_psnr_db':a['psnr_db'],'parent_psnr_db':b['psnr_db'],'validation_mse':a['mse'],'validation_cases_psnr':a['cases_psnr']}


def train(parent,config,out,gpu,steps,epochs,until,lr,resume):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=str(gpu) or not torch.cuda.is_available():raise RuntimeError('GPU visibility mismatch')
    if not 1<=until<=epochs or steps<1 or lr<=0:raise ValueError('Invalid training schedule')
    cfg=validate_train(yaml.safe_load(config.read_text()),2);cfg['steps_per_epoch']['2']=steps;seed_all(cfg['seed'],cfg['deterministic'],cfg['threads'])
    ck=load_checkpoint(parent,False);manifest=Path(ck['manifest']);split=ck['split'];rows=validate_manifest(manifest,split,verified=manifest.with_name('verified_pairs.json'));data=snapshot(rows,split)
    if data!=ck['data_snapshot'] or len(ck['validation_samples'])!=12:raise ValueError('Data/validation snapshot mismatch')
    train_rows=[r for r in rows if str(r['animal_id']) in split['train']];val_rows=[r for r in rows if str(r['animal_id']) in split['val']]
    samples=ck['validation_samples'];host_hash=sha256(parent)
    setup={'parent_sha256':host_hash,'steps_per_epoch':steps,'epochs':epochs,'lr':lr,'poly_power':.9,'config':cfg,
           'code_fingerprint':code_fingerprint(),'script_sha256':sha256(Path(__file__)),'validation_samples':samples,'data_snapshot':data}
    sig=canonical_hash(setup);out.mkdir(parents=True,exist_ok=True);cdir=out/'checkpoints';cdir.mkdir(exist_ok=True)
    def publish(phase,**v):atomic_json(out/'live.json',{'phase':phase,'timestamp':datetime.now().astimezone().isoformat(timespec='seconds'),'pid':os.getpid(),'physical_gpu':gpu,**v})
    with (out/'workflow.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);(out/'train.pid').write_text(f'{os.getpid()}\n')
        host=model_from_checkpoint(ck).cuda().eval().requires_grad_(False);net=RawNativeResidual().cuda();opt=torch.optim.Adam(net.parameters(),lr=lr,betas=tuple(cfg['betas']))
        scheduler=torch.optim.lr_scheduler.PolynomialLR(opt,total_iters=epochs,power=.9);scaler=torch.cuda.amp.GradScaler(enabled=cfg['amp']);start=1;step=0;best=-float('inf')
        last=cdir/'last.pt'
        if resume:
            saved=torch.load(last,map_location='cpu',weights_only=False)
            if saved['signature']!=sig:raise ValueError('Pretraining resume mismatch')
            net.load_state_dict(saved['state_dict']);opt.load_state_dict(saved['optimizer']);scheduler.load_state_dict(saved['scheduler']);scaler.load_state_dict(saved['scaler']);restore_rng(saved['rng']);start=saved['epoch']+1;step=saved['step'];best=saved['best']
        elif (out/'train.jsonl').exists() or last.exists():raise FileExistsError('Use new output or --resume')
        atomic_json(out/'setup.json',setup);atomic_json(out/'validation_samples.json',samples)
        val=list(_loader(PatchDataset(val_rows,cfg,2,0,len(samples),samples),cfg,0,2))
        def payload(epoch):return {'kind':'native_residual_pretrain','epoch':epoch,'step':step,'best':best,'signature':sig,'parent_sha256':host_hash,
                    'state_dict':net.state_dict(),'optimizer':opt.state_dict(),'scheduler':scheduler.state_dict(),'scaler':scaler.state_dict(),'rng':rng_state(),'setup':setup}
        if not resume:
            v=_evaluate(host,net,val,cfg);best=v['validation_psnr_db'];append_jsonl(out/'train.jsonl',{'event':'initial_validation','epoch':0,**v});atomic_save(cdir/'best.pt',payload(0))
        try:
            for epoch in range(start,until+1):
                begin=time.perf_counter();net.train();totals=defaultdict(float);effective=0;overflows=0;rate=opt.param_groups[0]['lr'];torch.cuda.reset_peak_memory_stats()
                dataset=PatchDataset(train_rows,cfg,2,epoch,steps,balanced_cases=steps>=len(train_rows));loader=_loader(dataset,cfg,epoch,2)
                for i,item in enumerate(loader):
                    x=item['input'].cuda();gt=item['target'].cuda();valid=item['valid'].cuda();opt.zero_grad(set_to_none=True)
                    with torch.autocast('cuda',enabled=cfg['amp']):
                        with torch.no_grad():base=forward_volume(host,x)
                        pred,aux=net(x,base)
                    loss,parts=_loss(pred,aux,gt,valid)
                    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite residual loss')
                    scaler.scale(loss).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(net.parameters(),cfg['clip_grad']);scale=scaler.get_scale();scaler.step(opt);scaler.update()
                    if scaler.get_scale()<scale:overflows+=1
                    else:step+=1;effective+=1
                    for k,v in parts.items():totals[k]+=v
                    if i%4==3 or i==steps-1:append_jsonl(out/'train.jsonl',{'event':'batch','epoch':epoch,'draw':i,'step':step,'case_id':item['case_id'][0],**parts})
                    publish('training',epoch=epoch,draw=i+1,steps=step,until_epoch=until)
                v=_evaluate(host,net,val,cfg);scheduler.step();improved=v['validation_psnr_db']>best;best=max(best,v['validation_psnr_db'])
                row={'event':'epoch','epoch':epoch,'steps':step,'effective_updates':effective,'amp_overflows':overflows,'lr':rate,'seconds':time.perf_counter()-begin,
                     'peak_allocated_gib':torch.cuda.max_memory_allocated()/1024**3,**{f'train_{k}':v/steps for k,v in totals.items()},**v}
                archive=cdir/f'epoch_{epoch:04d}.pt';atomic_save(archive,payload(epoch));checkpoint_alias(archive,last)
                if improved:checkpoint_alias(archive,cdir/'best.pt')
                append_jsonl(out/'train.jsonl',row);print(row,flush=True)
            state=host.state_dict();frozen=all(torch.equal(v,state[k].detach().cpu()) for k,v in ck['state_dict'].items());assert frozen
            atomic_json(out/'summary.json',{'scope':'raw direct residual pretraining, no PIDA DA/gate, validation only','completed_epoch':until,'best_validation_psnr_db':best,'host_frozen':frozen,'parent_sha256':host_hash,'steps':step})
            publish('complete',completed_epoch=until,best_validation_psnr_db=best)
        except BaseException as e:publish('failed',error=str(e));raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,required=True);p.add_argument('--config',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--gpu',type=int,required=True)
    p.add_argument('--steps',type=int,default=88);p.add_argument('--epochs',type=int,default=20);p.add_argument('--until',type=int,default=6);p.add_argument('--lr',type=float,default=5e-4);p.add_argument('--resume',action='store_true');a=p.parse_args()
    train(a.parent,a.config,a.out,a.gpu,a.steps,a.epochs,a.until,a.lr,a.resume)
