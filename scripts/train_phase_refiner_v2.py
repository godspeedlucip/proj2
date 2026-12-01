"""Train only MARVEL motion and residual parameters; fixed validation selects best."""
from __future__ import annotations
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import shutil
import time
import numpy as np
import torch
from rstar_marvel.phase_data_v2 import DATA_ROOT,CACHE_ROOT,PhaseScan,cache_ready,gpu_sample,input_args,fixed_target_roi,scan_loss_weights,load_packed_bank,write_packed_bank
from rstar_marvel.bridge import Grid
from scripts.phase_oracle_v2 import ref_fields
from rstar_marvel.phase_refiner import PhaseRefiner,phase_refiner_loss,jacobian_determinant,restore_motion_state

def save(path,payload):
    temp=path.with_suffix('.tmp')
    torch.save(payload,temp)
    os.replace(temp,path)

def atomic_json(path,payload):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(payload,indent=2,allow_nan=False))
    os.replace(tmp,path)

def psnr(mse):
    return 10*math.log10((.05/.02)**2/max(mse,1e-15))

@torch.no_grad()
def validate(model,scans,full=True,motion=True,refine=True):
    model.eval()
    rows=[]
    for scan in scans:
        sum0=sum1=prior0=prior1=0.
        voxels=0
        covers=[]
        disps=[]
        folds=[]
        for i in range(len(scan.fixed)):
            sample=gpu_sample(scan.fixed_patch(i))
            t=len(scan.phases)
            targets=range(t) if full else (0,t//2,t-1)
            for phase in targets:
                roi=fixed_target_roi(sample,phase)
                if not bool(roi.any()):continue
                with torch.autocast('cuda',dtype=torch.float16):
                    pred,aux=model(*input_args(sample,phase),motion=motion,refine=refine)
                gt=sample['target'][phase]
                sum0+=float((sample['parent'][phase]-gt).square()[roi].sum())
                sum1+=float((pred-gt).square()[roi].sum())
                prior0+=float((sample['static']-gt).square()[roi].sum())
                prior1+=float((aux['dynamic']-gt).square()[roi].sum())
                voxels+=int(roi.sum())
                covers.append(float(aux['support'][roi].float().mean()))
                disps.append(float(aux['fields_mm'].norm(dim=1).amax()))
                folds.append(float((jacobian_determinant(aux['fields_mm'],sample['spacing'])<=0).float().mean()))
        if not voxels:raise ValueError('Unscorable fixed validation scan')
        row={'case':scan.cid,'baseline_psnr':psnr(sum0/voxels),'psnr':psnr(sum1/voxels),
             'static_prior_psnr':psnr(prior0/voxels),'dynamic_prior_psnr':psnr(prior1/voxels),
             'coverage':statistics.mean(covers),'max_field_mm':max(disps),'jacobian_nonpositive_fraction':statistics.mean(folds),'voxels':voxels}
        row['delta_psnr']=row['psnr']-row['baseline_psnr']
        rows.append(row)
    return {'scans':len(rows),'all_phases':full,'rows':rows,
            'mean_psnr':statistics.mean(r['psnr'] for r in rows),
            'mean_baseline_psnr':statistics.mean(r['baseline_psnr'] for r in rows),
            'delta_psnr':statistics.mean(r['delta_psnr'] for r in rows),
            'prior_delta_psnr':statistics.mean(r['dynamic_prior_psnr']-r['static_prior_psnr'] for r in rows),
            'coverage':statistics.mean(r['coverage'] for r in rows)}

def main(a):
    if not a.smoke:
        raise ValueError('True phase PAR is diagnostic only. Use train_observed_refiner.py for formal training.')
    if not torch.cuda.is_available():raise RuntimeError('GPU required')
    if a.populate_packed_bank and not a.packed_bank:raise ValueError('Need packed bank output path')
    torch.set_num_threads(4)
    torch.manual_seed(a.seed)
    rng=random.Random(a.seed)
    split=json.loads((DATA_ROOT/'scan_split.json').read_text())
    train=[c for c in split['train'] if cache_ready(a.cache,c)]
    val=[c for c in split['val'] if cache_ready(a.cache,c)]
    if a.subset_json:
        if not a.smoke:raise ValueError('Explicit subsets are only permitted for diagnostics')
        selection=json.loads(a.subset_json.read_text())
        if not set(selection['train_ids'])<=set(train) or not set(selection['val_ids'])<=set(val):
            raise ValueError('Requested subset not available on original data split')
        train=selection['train_ids'];val=selection['val_ids']
    if not train or not val:raise RuntimeError('No ready train or val cache')
    if not a.smoke and (train!=split['train'] or val!=split['val']):
        raise RuntimeError('Formal training requires all 44 train and all 6 validation caches')
    provenance=json.loads(a.provenance.read_text())
    for c in train+val:
        p=json.loads((a.cache/f'{c}.json').read_text())
        if p['parent_sha256']!=provenance['checkpoint_sha256'] or p['calibration_sha256']!=provenance['calibration_sha256']:raise ValueError('Cache origin differs')
    scans=[PhaseScan(c,'train',a.cache) for c in train]
    validations=[PhaseScan(c,'val',a.cache) for c in val]
    weights=scan_loss_weights({s.cid:s.report['metrics']['mse'] for s in scans}) if a.scan_balanced_loss else {c:1. for c in train}
    kwargs=dict(width=a.width,motion_width=a.motion_width,max_displacement_mm=a.max_displacement_mm,max_residual=a.max_residual,architecture=a.architecture)
    model=PhaseRefiner(**kwargs).cuda()
    init_identity=None
    if a.initialize_from:
        source=torch.load(a.initialize_from,map_location='cpu',weights_only=True)
        src=source['protocol']
        if (src['parent_sha256']!=provenance['checkpoint_sha256'] or src['calibration_sha256']!=provenance['calibration_sha256']
                or src['model_options']!=kwargs or source.get('stage')!='joint'
                or not set(src['train_ids'])<=set(train) or not set(src['val_ids'])<=set(val)):
            raise ValueError('Warm-start checkpoint is not the same model, frozen parent and allowed train/val subset')
        model.load_state_dict(source['model'],strict=True)
        init_identity={'sha256':hashlib.sha256(a.initialize_from.read_bytes()).hexdigest(),
                       'source_epoch':source['epoch'],'source_train_ids':src['train_ids']}
    if not 0<=a.warmup_prior_epochs<a.epochs or not 0<a.motion_lr_factor<=1:
        raise ValueError('Invalid motion warmup schedule')
    if a.pseudo_field_weight>0 and not a.warmup_prior_epochs:
        raise ValueError('Reference pseudo field supervision is only available in training warmup')
    if a.warmup_prior_epochs and (a.no_motion or a.prior_only):
        raise ValueError('Warmup is for the subsequent joint motion-refinement run')
    motion_params=[p for n,p in model.named_parameters() if n.startswith(('motion_encoder.','motion_decoder.'))]
    residual_params=[p for n,p in model.named_parameters() if not n.startswith(('motion_encoder.','motion_decoder.'))]
    initial_motion_lr=a.lr*(a.motion_lr_factor if a.initialize_from and not a.warmup_prior_epochs else 1.)
    opt=torch.optim.AdamW([{'params':motion_params,'lr':initial_motion_lr},{'params':residual_params}],lr=a.lr,weight_decay=1e-5)
    sched=torch.optim.lr_scheduler.PolynomialLR(opt,total_iters=a.epochs,power=.9)
    scaler=torch.cuda.amp.GradScaler()
    start=1;best=-float('inf');best_prior=-float('inf')
    motion=not a.no_motion
    refine=not a.prior_only
    protocol={'parent_sha256':provenance['checkpoint_sha256'],'calibration_sha256':provenance['calibration_sha256'],
              'train_ids':train,'val_ids':val,'smoke':a.smoke,'model_options':kwargs,'seed':a.seed,
              'steps_per_epoch':a.steps,'epochs':a.epochs,'bank_size':a.bank,'lr':a.lr,'motion':motion,'refine':refine,
              'prior_weight':a.prior_weight,'alignment_weight':a.alignment_weight,'phase_weight':a.phase_weight,'jacobian_weight':a.jacobian_weight,
              'scan_loss_weights':weights,'warmup_prior_epochs':a.warmup_prior_epochs,'motion_lr_factor':a.motion_lr_factor,
              'recon_weight':a.recon_weight,'shared_weight':a.shared_weight,'warmup_alignment_weight':a.warmup_alignment_weight,'warmup_prior_weight':a.warmup_prior_weight,
              'pseudo_field_weight':a.pseudo_field_weight,'pseudo_field_steps':a.pseudo_field_steps,
              'packed_bank':str(a.packed_bank) if a.packed_bank else None,'initialization':init_identity}
    a.out.mkdir(parents=True,exist_ok=True)
    if a.resume:
        ckpt=torch.load(a.out/'last.pt',weights_only=True,map_location='cpu')
        if ckpt['protocol']!=protocol:raise ValueError('Resume protocol differs')
        model.load_state_dict(ckpt['model']);opt.load_state_dict(ckpt['optimizer']);sched.load_state_dict(ckpt['scheduler'])
        scaler.load_state_dict(ckpt['scaler']);rng.setstate(ckpt['python_rng']);torch.set_rng_state(ckpt['torch_rng'])
        torch.cuda.set_rng_state(ckpt['cuda_rng'])
        start=ckpt['epoch']+1;best=ckpt['best'];best_prior=ckpt['best_prior']
    elif (a.out/'last.pt').exists():
        raise FileExistsError('Existing training run: specify resume')
    atomic_json(a.out/'protocol.json',protocol)
    origins={s.cid:s.training_bank(a.bank,a.seed) for s in scans}
    print('TRAIN',len(scans),'VAL',len(validations),'parameters',sum(p.numel() for p in model.parameters()),flush=True)
    if not a.smoke or a.preload or a.packed_bank:
        for i,s in enumerate(scans):
            path=a.packed_bank/f'{s.cid}.h5' if a.packed_bank else None
            if path and path.exists():load_packed_bank(s,origins[s.cid],path)
            elif a.smoke:
                for origin in origins[s.cid]:s.resident(origin)
            else:s.preload(origins[s.cid])
            if path and a.populate_packed_bank and not path.exists():
                if shutil.disk_usage(path.parent).free<20*1024**3:raise RuntimeError('Insufficient disk for MARVEL packed bank')
                write_packed_bank(s,origins[s.cid],path)
            print('PRELOAD TRAIN',i+1,len(scans),s.cid,len(s._resident),flush=True)
        for i,s in enumerate(validations):
            path=a.packed_bank/f'{s.cid}.h5' if a.packed_bank else None
            if path and path.exists():load_packed_bank(s,s.fixed,path)
            elif a.smoke:
                for origin in s.fixed:s.resident(origin)
            else:s.preload(s.fixed)
            if path and a.populate_packed_bank and not path.exists():write_packed_bank(s,s.fixed,path)
            print('PRELOAD VAL',i+1,len(validations),s.cid,flush=True)
    if start==1 and a.warmup_prior_epochs:
        initial_prior=validate(model,validations,True,motion,False)
        best_prior=initial_prior['prior_delta_psnr']
        atomic_json(a.out/'initial_prior_validation.json',initial_prior)
        save(a.out/'best_prior.pt',{'model':model.state_dict(),'epoch':0,'stage':'warmup_prior','protocol':protocol})
        print('INITIAL PRIOR',best_prior,'fixed validation; retain if warmup worsens',flush=True)
    reference_controls={}
    for epoch in range(start,a.epochs+1):
        warming=epoch<=a.warmup_prior_epochs
        stage='warmup_prior' if warming else ('joint' if refine else 'prior_only')
        phase_refine=refine and not warming
        if a.warmup_prior_epochs and epoch==a.warmup_prior_epochs+1:
            prior_checkpoint=torch.load(a.out/'best_prior.pt',map_location='cpu',weights_only=True)
            if prior_checkpoint['protocol']!=protocol or prior_checkpoint['stage']!='warmup_prior':
                raise ValueError('Warmup checkpoint provenance differs')
            restore_motion_state(model,prior_checkpoint['model'])
            for p in motion_params:opt.state.pop(p,None)
            opt.param_groups[0]['lr']*=a.motion_lr_factor
            print('JOINT TRANSITION from prior epoch',prior_checkpoint['epoch'],'prior gain',best_prior,
                  'motion LR',opt.param_groups[0]['lr'],flush=True)
        begin=time.monotonic()
        model.train()
        rows=[]
        # Balanced scan sampling. Use the same deterministic safe fixed ROI for both losses.
        order=[s for _ in range(math.ceil(a.steps/len(scans))) for s in rng.sample(scans,len(scans))][:a.steps]
        for j,s in enumerate(order):
            sample=gpu_sample(s.resident(rng.choice(origins[s.cid])))
            phase=rng.randrange(len(s.phases))
            roi=fixed_target_roi(sample,phase)
            if not roi.any():continue
            reference=None
            if warming and a.pseudo_field_weight>0:
                key=(s.cid,tuple(sample['origin']),phase)
                if key not in reference_controls:
                    grid=Grid.diagonal(tuple(sample['target'].shape[-3:]),s.spacing)
                    _,_,_,control=ref_fields(sample['target']*.02,sample['valid'],grid,phase,
                                             steps=a.pseudo_field_steps,return_control=True)
                    reference_controls[key]=control.cpu().half()
                reference=torch.nn.functional.interpolate(reference_controls[key].to('cuda',torch.float32),
                    size=sample['target'].shape[-3:],mode='trilinear',align_corners=False).clamp(-a.max_displacement_mm,a.max_displacement_mm)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):
                pred,aux=model(*input_args(sample,phase),motion=motion,refine=phase_refine)
                shared_target=None
                if a.architecture=='dual_resnet' and phase_refine and a.shared_weight>0:
                    v=sample['valid'].float()
                    shared_target=((sample['target']-sample['parent'])*v).sum(0)/v.sum(0).clamp_min(1)
                loss,report=phase_refiner_loss(pred,aux,sample['target'][phase],roi,
                    prior_weight=a.warmup_prior_weight if warming else a.prior_weight,
                    source_gt=sample['target'] if motion else None,
                    alignment_weight=a.warmup_alignment_weight if warming else a.alignment_weight,
                    spacing=sample['spacing'],phase_weight=a.phase_weight,jacobian_weight=a.jacobian_weight,
                    recon_weight=0. if warming else a.recon_weight,shared_target=shared_target,shared_weight=a.shared_weight,
                    reference_fields=reference,field_weight=a.pseudo_field_weight if warming else 0.)
            loss=loss*weights[s.cid]
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            scaler.step(opt)
            scaler.update()
            report['loss']=float(loss.detach())
            report['base_mse']=float((sample['parent'][phase]-sample['target'][phase]).square()[roi].mean())
            rows.append(report)
            if j==0 or (j+1)%20==0:print('STEP',epoch,j+1,'loss',round(report['loss'],6),'base',round(report['base_mse'],6),'coverage',round(report['coverage'],3),flush=True)
            del sample,pred,aux,loss
        sched.step()
        full=epoch%a.full_val_every==0 or epoch==a.epochs or epoch==a.warmup_prior_epochs or a.smoke
        validation=validate(model,validations,full,motion,phase_refine)
        train_mean={k:statistics.mean(r[k] for r in rows) for k in rows[0]}
        info={'epoch':epoch,'stage':stage,'steps':len(rows),'train':train_mean,'validation':validation,'motion_lr':opt.param_groups[0]['lr'],'lr':opt.param_groups[1]['lr'],'seconds':time.monotonic()-begin}
        atomic_json(a.out/f'epoch_{epoch:04d}.json',info)
        is_best=full and not warming and validation['delta_psnr']>best
        is_best_prior=full and warming and validation['prior_delta_psnr']>best_prior
        if is_best:best=validation['delta_psnr']
        if is_best_prior:best_prior=validation['prior_delta_psnr']
        payload={'model':model.state_dict(),'optimizer':opt.state_dict(),'scheduler':sched.state_dict(),'scaler':scaler.state_dict(),
                 'epoch':epoch,'stage':stage,'best':best,'best_prior':best_prior,'protocol':protocol,'python_rng':rng.getstate(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state()}
        save(a.out/'last.pt',payload)
        if is_best:save(a.out/'best.pt',payload)
        if is_best_prior:save(a.out/'best_prior.pt',payload)
        if full:save(a.out/f'epoch_{epoch:04d}.pt',payload)
        print('EPOCH',epoch,stage,'train recon',round(train_mean['recon_mse'],6),'val delta',round(validation['delta_psnr'],4),
              'prior delta',round(validation['prior_delta_psnr'],4),'coverage',round(validation['coverage'],4),'full',full,'best',best,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,default=CACHE_ROOT);p.add_argument('--provenance',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--epochs',type=int,default=60);p.add_argument('--steps',type=int,default=200)
    p.add_argument('--width',type=int,default=16);p.add_argument('--motion-width',type=int,default=8)
    p.add_argument('--architecture',choices=['plain','resnet','dual_resnet'],default='plain')
    p.add_argument('--max-displacement-mm',type=float,default=4.);p.add_argument('--max-residual',type=float,default=.35)
    p.add_argument('--prior-weight',type=float,default=.05);p.add_argument('--alignment-weight',type=float,default=.08)
    p.add_argument('--recon-weight',type=float,default=1.);p.add_argument('--shared-weight',type=float,default=.3)
    p.add_argument('--warmup-prior-weight',type=float,default=.05);p.add_argument('--warmup-alignment-weight',type=float,default=1.)
    p.add_argument('--phase-weight',type=float,default=.0001);p.add_argument('--jacobian-weight',type=float,default=.001)
    p.add_argument('--lr',type=float,default=3e-4);p.add_argument('--seed',type=int,default=2026);p.add_argument('--bank',type=int,default=16)
    p.add_argument('--full-val-every',type=int,default=5);p.add_argument('--smoke',action='store_true');p.add_argument('--resume',action='store_true')
    p.add_argument('--subset-json',type=Path);p.add_argument('--preload',action='store_true');p.add_argument('--packed-bank',type=Path);p.add_argument('--initialize-from',type=Path);p.add_argument('--populate-packed-bank',action='store_true')
    p.add_argument('--scan-balanced-loss',action='store_true')
    p.add_argument('--warmup-prior-epochs',type=int,default=0);p.add_argument('--motion-lr-factor',type=float,default=.2)
    p.add_argument('--pseudo-field-weight',type=float,default=0.);p.add_argument('--pseudo-field-steps',type=int,default=45)
    p.add_argument('--no-motion',action='store_true');p.add_argument('--prior-only',action='store_true')
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/'train.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        (a.out/'train.pid').write_text(str(os.getpid()))
        main(a)
