"""Train MARVEL only from strict observation-only banks (no real PAR)."""
from __future__ import annotations
import argparse,copy,fcntl,hashlib,json,math,os,random,statistics,time
from pathlib import Path
import torch
from rstar_marvel.observed_data import DATA_ROOT,SCHEMA,ObservedBank,CombinedObservedBank,flip_observed_xy,crop_sampling_weights,observed_scan_loss_weights
from rstar_marvel.phase_data_v2 import gpu_sample,fixed_target_roi
from rstar_marvel.observed_refiner import ObservedMotionRefiner,observed_loss,target_alignment_sse,update_ema,initialize_sequence_context,initialize_registration_refiner,initialize_dense_temporal,freeze_except_phase_residual,freeze_except_context_residual
from rstar_marvel.phase_refiner import jacobian_determinant,restore_motion_state
from rstar_marvel.observed_motion_labels import MOTION_LABEL_SCHEMA,MotionLabelBank
from rstar_marvel.observed_guidance import compose_guided_prediction,guided_shared_target,build_guidance
from rstar_marvel.observed_encoding import HALF_ENCODING

def save(path,payload):
    tmp=path.with_suffix('.tmp');torch.save(payload,tmp);os.replace(tmp,path)
def atomic_json(path,payload):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(payload,indent=2,allow_nan=False));os.replace(tmp,path)
def psnr(mse):return 10*math.log10(2.5**2/max(mse,1e-15))
def forward(model,s,targets,*,motion=True,refine=True):
    return model(s['parent'],s['sparse'],s['static'],s['spacing'],targets,s['coords'],motion=motion,refine=refine)

@torch.no_grad()
def validate(model,scans,*,full=True,motion=True,refine=True,target_batch=2,guidance=None,fine_scale=.75,coarse_scale=.5):
    model.eval();rows=[]
    registration=getattr(model,'architecture',None)=='registration'
    for scan in scans:
        s0=s1=p0=p1=0.;a0=a1=0.;an=0;n=0;covers=[];maxd=[];folds=[];fused=[0.,0.,0.,0.]
        for origin in scan.fixed:
            sample=gpu_sample(scan.resident(origin))
            guided=None if guidance is None else torch.as_tensor(guidance[scan.cid][tuple(origin)],device='cuda',dtype=torch.float32)
            t=len(scan.phases);targets=list(range(t)) if full else sorted(set((0,t//2,t-1)))
            for i in range(0,len(targets),target_batch):
                ids=targets[i:i+target_batch]
                roi=torch.stack([fixed_target_roi(sample,j) for j in ids])
                if not roi.any():continue
                with torch.autocast('cuda',dtype=torch.float16):
                    pred,aux=forward(model,sample,ids,motion=motion,refine=refine)
                    if guided is not None:pred=compose_guided_prediction(sample['parent'][ids],pred,guided[ids],fine_scale,coarse_scale)
                gt=sample['target'][ids]
                s0+=float((sample['parent'][ids]-gt).square()[roi].sum())
                s1+=float((pred-gt).square()[roi].sum())
                p0+=float((sample['static'][None]-gt).square()[roi].sum())
                p1+=float((aux['dynamic']-gt).square()[roi].sum())
                n+=int(roi.sum())
                if registration:
                    base=sample['parent'][ids];delta=aux['aligned_parent_mean']-base
                    for j,alpha in enumerate((.25,.5,.75,1.)):
                        fused[j]+=float((base+alpha*delta-gt).square()[roi].sum())
                if not refine:
                    before,after,count=target_alignment_sse(sample['target'],ids,aux['sampling_grid'],roi)
                    a0+=float(before);a1+=float(after);an+=count
                covers.append(float(aux['support'][roi].float().mean()))
                maxd.append(float(aux['fields_mm'].norm(dim=2).amax()))
                d=aux['fields_mm'];folds.append(float((jacobian_determinant(d.flatten(0,1),sample['spacing'])<=0).float().mean()))
        if not n:raise ValueError('Empty fixed validation ROI')
        row={'case':scan.cid,'baseline_psnr':psnr(s0/n),'psnr':psnr(s1/n),'static_prior_psnr':psnr(p0/n),
             'dynamic_prior_psnr':psnr(p1/n),'coverage':statistics.mean(covers),'max_field_mm':max(maxd),
             'jacobian_nonpositive_fraction':statistics.mean(folds),'voxels':n}
        if not refine:
            row.update(alignment_before_mse=a0/max(an,1),alignment_after_mse=a1/max(an,1),
                       alignment_gain_db=10*math.log10(max(a0,1e-15)/max(a1,1e-15)))
        if registration:row['fusion_delta_db']={str(alpha):psnr(v/n)-row['baseline_psnr'] for alpha,v in zip((.25,.5,.75,1.),fused)}
        row['delta_psnr']=row['psnr']-row['baseline_psnr'];rows.append(row)
    result={'scans':len(rows),'all_phases':full,'rows':rows,'mean_psnr':statistics.mean(r['psnr'] for r in rows),
            'mean_baseline_psnr':statistics.mean(r['baseline_psnr'] for r in rows),
            'delta_psnr':statistics.mean(r['delta_psnr'] for r in rows),
            'prior_delta_psnr':statistics.mean(r['dynamic_prior_psnr']-r['static_prior_psnr'] for r in rows),
            'coverage':statistics.mean(r['coverage'] for r in rows)}
    if not refine:result['alignment_gain_db']=statistics.mean(r['alignment_gain_db'] for r in rows)
    if registration:result['fusion_delta_db']={k:statistics.mean(r['fusion_delta_db'][k] for r in rows) for k in rows[0]['fusion_delta_db']}
    return result

def main(a):
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    torch.set_num_threads(4);torch.manual_seed(a.seed);rng=random.Random(a.seed)
    p=json.loads(a.provenance.read_text());split=json.loads((DATA_ROOT/'scan_split.json').read_text())
    train=[c for c in split['train'] if (a.banks/f'{c}.h5').is_file()]
    val=[c for c in split['val'] if (a.banks/f'{c}.h5').is_file()]
    if a.subset_json:
        if not a.smoke:raise ValueError('Subsets only for diagnostic training')
        s=json.loads(a.subset_json.read_text());train=s['train_ids'];val=s['val_ids']
        if not set(train)<=set(split['train']) or not set(val)<=set(split['val']):raise ValueError('Unexpected scan')
    if not 0<=a.ema_decay<1:raise ValueError('Invalid EMA setting')
    if not a.smoke and (train!=split['train'] or val!=split['val']):raise ValueError('Formal run requires 44 train and 6 val')
    if not train or not val or not 0<=a.warmup<a.epochs or a.targets<1:raise ValueError('Invalid run')
    scans=[ObservedBank(a.banks/f'{c}.h5',p) for c in train];vs=[ObservedBank(a.banks/f'{c}.h5',p) for c in val]
    if a.additional_banks:
        if a.teacher_banks:raise ValueError('Combined banks are not compatible with separately indexed motion teachers')
        scans=[CombinedObservedBank(s,ObservedBank(a.additional_banks/f'{s.cid}.h5',p)) for s in scans]
    for bank,c in zip(scans+vs,train+val):
        if bank.cid!=c or bank.split!=('train' if c in train else 'val'):raise ValueError('Bank split mismatch')
    if any(len(s.origins)<a.bank for s in scans):raise ValueError('Missing requested bank crops')
    origins={s.cid:s.origins[:a.bank] for s in scans}
    teachers={};teacher_origins={};teacher_hashes={}
    if a.teacher_banks:
        if a.architecture!='registration' or not 0<=a.teacher_joint_fraction<=1 or min(a.teacher_weight,a.teacher_joint_weight)<0:raise ValueError('Invalid motion label training protocol')
        for s in scans:
            path=a.teacher_banks/f'{s.cid}.h5';tb=MotionLabelBank(path,s,p)
            if tb.meta['max_mm']!=a.max_displacement_mm:raise ValueError('Teacher displacement bound mismatch')
            if a.bank>=len(tb.origins) and not set(tb.origins)<=set(origins[s.cid]):
                # Keep all teacher-supervised locations in a smaller resident
                # bank, then fill from the original deterministic crop order.
                origins[s.cid]=tuple(tb.origins)+tuple(o for o in s.origins if o not in set(tb.origins))[:a.bank-len(tb.origins)]
            oo=tuple(o for o in tb.origins if o in origins[s.cid])
            if not oo:raise ValueError('No matching train teacher crops')
            teachers[s.cid]=tb;teacher_origins[s.cid]=oo;teacher_hashes[s.cid]=hashlib.sha256(path.read_bytes()).hexdigest()
    weights=observed_scan_loss_weights({s.cid:s.baseline_mse for s in scans},a.scan_weight_power)
    kwargs=dict(width=a.width,motion_width=a.motion_width,max_displacement_mm=a.max_displacement_mm,max_residual=a.max_residual)
    if a.architecture!='mean':kwargs['architecture']=a.architecture
    model=ObservedMotionRefiner(**kwargs).cuda()
    init=None
    if a.initialize_from:
        ck=torch.load(a.initialize_from,map_location='cpu',weights_only=True);op=ck['protocol']
        old_options=op['model_options'];extend=(a.architecture in ('sequence','registration','dense_temporal') and old_options=={k:v for k,v in kwargs.items() if k!='architecture'})
        allowed_train=set(split['train']) if a.smoke else set(train)
        if op.get('schema')!=SCHEMA or ck['stage']!='joint' or (old_options!=kwargs and not extend) or op['parent_sha256']!=p['checkpoint_sha256'] or op['calibration_sha256']!=p['calibration_sha256'] or not set(op['train_ids'])<=allowed_train or not set(op['val_ids'])<=set(val):
            raise ValueError('Warm start must be a compatible no-PAR checkpoint')
        if extend and a.architecture=='sequence':initialize_sequence_context(model,ck['model'])
        elif extend and a.architecture=='registration':initialize_registration_refiner(model,ck['model'])
        elif extend and a.architecture=='dense_temporal':initialize_dense_temporal(model,ck['model'])
        else:model.load_state_dict(ck['model'])
        init={'sha256':hashlib.sha256(a.initialize_from.read_bytes()).hexdigest(),'epoch':ck['epoch']}
        if extend:init[a.architecture+'_extension']=True
    motion_init=None
    if a.initialize_motion_from:
        ck=torch.load(a.initialize_motion_from,map_location='cpu',weights_only=True);op=ck['protocol']
        if a.architecture!='registration' or op.get('schema')!=SCHEMA or op['model_options']!=kwargs or ck.get('stage') not in ('joint','warmup_prior') or op['parent_sha256']!=p['checkpoint_sha256'] or op['calibration_sha256']!=p['calibration_sha256'] or not set(op['train_ids'])<=set(train) or not set(op['val_ids'])<=set(val):
            raise ValueError('Motion warm start requires compatible no-PAR training checkpoint')
        restore_motion_state(model,ck['model']);motion_init={'sha256':hashlib.sha256(a.initialize_motion_from.read_bytes()).hexdigest(),'epoch':ck['epoch'],'stage':ck['stage']}
    if a.phase_only:
        if not a.initialize_from or a.warmup or a.shared_weight!=0 or a.prior_weight!=0 or a.alignment_weight!=0:raise ValueError('Phase-only fine tuning requires a joint warm start and no frozen-branch auxiliary loss')
        freeze_except_phase_residual(model)
    if a.context_only:
        if a.phase_only or not a.initialize_from or a.warmup or a.shared_weight!=0 or a.prior_weight!=0 or a.alignment_weight!=0 or not math.isfinite(a.context_penalty) or a.context_penalty<0:raise ValueError('Context-only fine tuning requires a joint warm start and no frozen-branch auxiliary loss')
        freeze_except_context_residual(model)
    elif a.context_penalty!=0:raise ValueError('Context penalty is specific to the frozen-base extension')
    motion_params=[v for n,v in model.named_parameters() if n.startswith('motion_')]
    recon_params=[v for n,v in model.named_parameters() if not n.startswith('motion_')]
    motion=not a.no_motion
    if a.warmup and not motion:raise ValueError('No motion warmup without motion')
    if bool(a.coarse_guidance_checkpoint)!=bool(a.coarse_guidance_banks) or (a.coarse_guidance_checkpoint and (a.warmup or not 0<a.fine_guidance_scale<=2 or not 0<=a.coarse_guidance_scale<=2)):
        raise ValueError('Coarse guidance requires joint training and explicit valid strengths')
    if bool(a.aniso_guidance_checkpoint)!=bool(a.aniso_guidance_banks) or (a.aniso_guidance_checkpoint and (not a.coarse_guidance_checkpoint or not 0<=a.aniso_guidance_scale<=2)):
        raise ValueError('Anisotropic guidance requires frozen coarse guidance')
    if bool(a.aniso_reference_checkpoint)!=bool(a.aniso_reference_weights) or (a.aniso_reference_checkpoint and (not a.aniso_guidance_checkpoint or len(a.aniso_reference_weights)!=len(a.aniso_reference_checkpoint)+1 or len(set([a.aniso_guidance_checkpoint,*a.aniso_reference_checkpoint]))!=len(a.aniso_reference_checkpoint)+1 or any(not math.isfinite(v) or v<=0 for v in a.aniso_reference_weights))):raise ValueError('Invalid complementary anisotropic guidance')
    if len(a.fine_reference_checkpoint)!=len(a.fine_reference_scales) or (a.fine_reference_checkpoint and (not a.coarse_guidance_checkpoint or len(set(a.fine_reference_checkpoint))!=len(a.fine_reference_checkpoint) or any(not math.isfinite(v) or not 0<v<=2 for v in a.fine_reference_scales) or sum(a.fine_reference_scales)>2 or a.fine_reference_target_batch<1)):raise ValueError('Invalid complementary fine guidance')
    opt=torch.optim.AdamW([{'params':motion_params,'lr':a.lr},{'params':recon_params,'lr':a.lr}],weight_decay=1e-5)
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda e:max(.02,(1-min(e,a.epochs)/a.epochs)**.9))
    scaler=torch.cuda.amp.GradScaler()
    protocol=dict(schema=SCHEMA,input_contract=['parent','sparse','static','spacing','targets','coords'],
                  parent_sha256=p['checkpoint_sha256'],calibration_sha256=p['calibration_sha256'],train_ids=train,val_ids=val,
                  smoke=a.smoke,model_options=kwargs,motion=motion,refine=True,epochs=a.epochs,steps=a.steps,bank=a.bank,
                  targets=a.targets,seed=a.seed,lr=a.lr,warmup=a.warmup,motion_lr_factor=a.motion_lr_factor,
                  shared_weight=a.shared_weight,prior_weight=a.prior_weight,alignment_weight=a.alignment_weight,
                  temporal_weight=a.temporal_weight,motion_selection="fixed_label_alignment",flip_xy=a.flip_xy,hard_crop_weight=a.hard_crop_weight,ema_decay=a.ema_decay,initialization=init,full_val_every=a.full_val_every,scan_loss_weights=weights)
    if a.phase_only:protocol['phase_only']=True
    if a.context_only:protocol.update(context_only=True,context_penalty=a.context_penalty)
    if a.scan_weight_power!=1.:protocol['scan_weight_power']=a.scan_weight_power
    if any(s.recipe.get('sampling') for s in scans):
        policy='combined_original_and_corrected_expanded' if a.additional_banks else 'balanced_new_train_error_uniform'
        if not all(s.recipe.get('sampling')==policy and s.recipe.get('encoding')==HALF_ENCODING for s in scans):raise ValueError('Mixed or unchecked train crop sampling/encoding')
        protocol['bank_sampling']=dict(policy=policy,encoding=HALF_ENCODING,
            origins_sha256={s.cid:hashlib.sha256(json.dumps([[int(x) for x in o] for o in origins[s.cid]],separators=(',',':')).encode()).hexdigest() for s in scans},
            seeds={s.cid:s.recipe['sampling_seed'] for s in scans})
    if a.coarse_guidance_checkpoint:protocol['coarse_guidance']=dict(checkpoint_sha256=hashlib.sha256(a.coarse_guidance_checkpoint.read_bytes()).hexdigest(),fine_scale=a.fine_guidance_scale,coarse_scale=a.coarse_guidance_scale,source='frozen_observed_image_coarse')
    if a.aniso_guidance_checkpoint:protocol['coarse_guidance'].update(aniso_checkpoint_sha256=hashlib.sha256(a.aniso_guidance_checkpoint.read_bytes()).hexdigest(),aniso_scale=a.aniso_guidance_scale,source='frozen_observed_image_coarse_mixture')
    if a.aniso_reference_checkpoint:protocol['coarse_guidance'].update(aniso_reference_sha256=[hashlib.sha256(x.read_bytes()).hexdigest() for x in a.aniso_reference_checkpoint],aniso_reference_weights=[float(w/sum(a.aniso_reference_weights)) for w in a.aniso_reference_weights])
    if a.fine_reference_checkpoint:protocol['coarse_guidance'].update(fine_reference_sha256=[hashlib.sha256(x.read_bytes()).hexdigest() for x in a.fine_reference_checkpoint],fine_reference_scales=list(a.fine_reference_scales),fine_reference_target_batch=a.fine_reference_target_batch,source='frozen_observed_complete_image_mixture')
    if teachers:protocol['motion_supervision']=dict(schema=MOTION_LABEL_SCHEMA,source='train_GT_images_only_loss_targets',sha256=teacher_hashes,warmup_weight=a.teacher_weight,joint_weight=a.teacher_joint_weight,joint_fraction=a.teacher_joint_fraction)
    if motion_init:protocol['motion_initialization']=motion_init
    a.out.mkdir(parents=True,exist_ok=True);start=1;best=-float('inf');best_prior=-float('inf');ema=None
    if a.resume:
        ck=torch.load(a.out/'last.pt',map_location='cpu',weights_only=True)
        if ck['protocol']!=protocol:raise ValueError('Resume protocol mismatch')
        model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);sched.load_state_dict(ck['scheduler']);scaler.load_state_dict(ck['scaler'])
        rng.setstate(ck['python_rng']);torch.set_rng_state(ck['torch_rng']);torch.cuda.set_rng_state(ck['cuda_rng'])
        start=ck['epoch']+1;best=ck['best'];best_prior=ck['best_prior']
        if ck.get('ema_model') is not None:
            ema=copy.deepcopy(model).eval().requires_grad_(False);ema.load_state_dict(ck['ema_model'])
    elif (a.out/'last.pt').exists():raise FileExistsError('Run already exists')
    atomic_json(a.out/'protocol.json',protocol)
    print('NO PAR TRAIN',len(scans),'VAL',len(vs),'parameters',sum(x.numel() for x in model.parameters()),flush=True)
    for i,s in enumerate(scans):
        s.preload(origins[s.cid]);print('PRELOAD TRAIN',i+1,len(scans),s.cid,len(s._resident),flush=True)
    for i,s in enumerate(vs):
        s.preload(s.fixed);print('PRELOAD VAL',i+1,len(vs),s.cid,flush=True)
    guidance=None
    effective_coarse_scale=a.coarse_guidance_scale
    if a.coarse_guidance_checkpoint:
        extra={}
        if a.aniso_guidance_checkpoint:
            extra=dict(aniso_checkpoint=a.aniso_guidance_checkpoint,aniso_dir=a.aniso_guidance_banks,old_scale=a.coarse_guidance_scale,aniso_scale=a.aniso_guidance_scale);effective_coarse_scale=1.
        if a.aniso_reference_checkpoint:extra.update(aniso_reference_checkpoints=a.aniso_reference_checkpoint,aniso_reference_weights=a.aniso_reference_weights)
        if a.fine_reference_checkpoint:
            extra.update(fine_checkpoints=a.fine_reference_checkpoint,fine_scales=a.fine_reference_scales,fine_target_batch=a.fine_reference_target_batch)
            if not a.aniso_guidance_checkpoint:
                extra.update(old_scale=a.coarse_guidance_scale);effective_coarse_scale=1.
        guidance=build_guidance(a.coarse_guidance_checkpoint,a.coarse_guidance_banks,scans+vs,{**origins,**{s.cid:s.fixed for s in vs}},p,split,**extra)
    def vscore(m,**kw):return validate(m,vs,guidance=guidance,fine_scale=a.fine_guidance_scale,coarse_scale=effective_coarse_scale,**kw)
    crop_probs={s.cid:crop_sampling_weights(s,origins[s.cid],a.hard_crop_weight) for s in scans} if a.hard_crop_weight else {}
    if start==1 and a.warmup:
        v=vscore(model,full=True,motion=motion,refine=False,target_batch=a.targets)
        best_prior=v['alignment_gain_db'];atomic_json(a.out/'initial_prior_validation.json',v)
        save(a.out/'best_prior.pt',{'model':model.state_dict(),'epoch':0,'stage':'warmup_prior','protocol':protocol})
    for e in range(start,a.epochs+1):
        warming=e<=a.warmup;stage='warmup_prior' if warming else 'joint'
        if a.warmup and e==a.warmup+1:
            checkpoint=torch.load(a.out/'best_prior.pt',map_location='cpu',weights_only=True)
            restore_motion_state(model,checkpoint['model'])
            for v in motion_params:opt.state.pop(v,None)
            # LambdaLR otherwise resets the LR from initial base_lrs; change scheduler base for motion only.
            opt.param_groups[0]['lr']*=a.motion_lr_factor;sched.base_lrs[0]*=a.motion_lr_factor
            print('JOINT TRANSITION',checkpoint['epoch'],'alignment gain',best_prior,flush=True)
        if not warming and a.ema_decay and ema is None:
            ema=copy.deepcopy(model).eval().requires_grad_(False)
        begin=time.monotonic();model.train();rows=[]
        order=[s for _ in range(math.ceil(a.steps/len(scans))) for s in rng.sample(scans,len(scans))][:a.steps]
        for j,s in enumerate(order):
            use_teacher=bool(teachers) and (warming or rng.random()<a.teacher_joint_fraction)
            if use_teacher:origin=rng.choice(teacher_origins[s.cid])
            else:origin=rng.choices(origins[s.cid],weights=crop_probs[s.cid],k=1)[0] if a.hard_crop_weight else rng.choice(origins[s.cid])
            sample=gpu_sample(s.resident(origin))
            guided=None if guidance is None else torch.as_tensor(guidance[s.cid][tuple(origin)],device='cuda',dtype=torch.float32)
            flips=(rng.random()<.5,rng.random()<.5) if a.flip_xy else (False,False)
            if a.flip_xy:
                sample=flip_observed_xy(sample,flips)
                dims=[i-2 for i,v in enumerate(flips) if v]
                if guided is not None and dims:guided=guided.flip(dims)
            candidates=teachers[s.cid].target_ids(origin) if use_teacher else list(range(len(s.phases)))
            ids=sorted(rng.sample(list(candidates),min(a.targets,len(candidates))))
            roi=torch.stack([fixed_target_roi(sample,t) for t in ids])
            if not roi.any():continue
            refs=teachers[s.cid].fields(origin,ids,sample['parent'].shape[-3:],sample['parent'].device,flips) if use_teacher else None
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):
                pred,aux=forward(model,sample,ids,motion=motion,refine=not warming)
                v=sample['valid'].float()
                shared_target=None if warming else ((sample['target']-sample['parent'])*v).sum(0)/v.sum(0).clamp_min(1)
                if guided is not None:
                    pred=compose_guided_prediction(sample['parent'][ids],pred,guided[ids],a.fine_guidance_scale,effective_coarse_scale)
                    shared_target=guided_shared_target(sample['target'],sample['parent'],guided,sample['valid'],a.fine_guidance_scale,effective_coarse_scale)
                loss,rep=observed_loss(pred,aux,sample['target'][ids],roi,spacing=sample['spacing'],
                    source_gt=sample['target'] if motion else None,shared_target=shared_target,
                    prior_weight=0. if warming else a.prior_weight,alignment_weight=1. if warming else a.alignment_weight,
                    recon_weight=0. if warming else 1.,shared_weight=0. if warming else a.shared_weight,
                    temporal_weight=0. if warming else a.temporal_weight,reference_fields=refs,
                    field_weight=(a.teacher_weight if warming else a.teacher_joint_weight) if use_teacher else 0.)
            if a.context_only and a.context_penalty:
                correction=aux['context_residual']*(a.fine_guidance_scale if guided is not None else 1.)
                loss=loss+a.context_penalty*correction.square()[roi].mean()
            loss=loss*weights[s.cid]
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite observed loss')
            scaler.scale(loss).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            scaler.step(opt);scaler.update()
            if ema is not None and not warming:update_ema(ema,model,a.ema_decay)
            rep['loss']=float(loss.detach());rep['base_mse']=float((sample['parent'][ids]-sample['target'][ids]).square()[roi].mean())
            rows.append(rep)
            if j==0 or (j+1)%20==0:print('STEP',e,j+1,'loss',round(rep['loss'],6),'base',round(rep['base_mse'],6),'coverage',round(rep['coverage'],4),flush=True)
            del sample,pred,aux,loss,refs,guided
        sched.step()
        full=warming or e%a.full_val_every==0 or e==a.epochs or a.smoke
        chosen=model;selected_weights='raw';ema_val=raw_val=None
        if ema is not None and not warming:
            ema_val=vscore(ema,full=full,motion=motion,refine=True,target_batch=a.targets)
            v=ema_val;chosen=ema;selected_weights='ema'
            if full:
                raw_val=vscore(model,full=True,motion=motion,refine=True,target_batch=a.targets)
                if raw_val['delta_psnr']>ema_val['delta_psnr']:
                    v=raw_val;chosen=model;selected_weights='raw'
        else:v=vscore(model,full=full,motion=motion,refine=not warming,target_batch=a.targets)
        tm={k:statistics.mean(r[k] for r in rows) for k in rows[0]}
        info={'epoch':e,'stage':stage,'steps':len(rows),'train':tm,'validation':v,'lr':opt.param_groups[1]['lr'],'motion_lr':opt.param_groups[0]['lr'],'seconds':time.monotonic()-begin,'selected_weights':selected_weights,'validation_ema':ema_val,'validation_raw':raw_val}
        atomic_json(a.out/f'epoch_{e:04d}.json',info)
        is_best=full and not warming and v['delta_psnr']>best
        is_prior=full and warming and v['alignment_gain_db']>best_prior
        if is_best:best=v['delta_psnr']
        if is_prior:best_prior=v['alignment_gain_db']
        payload=dict(model=model.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),scaler=scaler.state_dict(),
                     epoch=e,stage=stage,best=best,best_prior=best_prior,protocol=protocol,python_rng=rng.getstate(),
                     torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),ema_model=ema.state_dict() if ema is not None else None)
        save(a.out/'last.pt',payload)
        candidate=dict(payload,model=chosen.state_dict(),selected_weights=selected_weights)
        if is_best:save(a.out/'best.pt',candidate)
        if is_prior:save(a.out/'best_prior.pt',payload)
        if full:save(a.out/f'epoch_{e:04d}.pt',candidate)
        print('EPOCH',e,stage,'val delta',round(v['delta_psnr'],4),'prior delta',round(v['prior_delta_psnr'],4),'coverage',round(v['coverage'],4),'best',best,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--provenance',type=Path,required=True);p.add_argument('--banks',type=Path,required=True);p.add_argument('--additional-banks',type=Path);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--epochs',type=int,default=100);p.add_argument('--steps',type=int,default=200);p.add_argument('--bank',type=int,default=24)
    p.add_argument('--targets',type=int,default=2);p.add_argument('--width',type=int,default=24);p.add_argument('--motion-width',type=int,default=12)
    p.add_argument('--architecture',choices=['mean','sequence','registration','dense_temporal'],default='mean')
    p.add_argument('--max-displacement-mm',type=float,default=4.);p.add_argument('--max-residual',type=float,default=.4)
    p.add_argument('--warmup',type=int,default=4);p.add_argument('--motion-lr-factor',type=float,default=.3)
    p.add_argument('--lr',type=float,default=2e-4);p.add_argument('--shared-weight',type=float,default=.3)
    p.add_argument('--prior-weight',type=float,default=.03);p.add_argument('--alignment-weight',type=float,default=.08)
    p.add_argument('--temporal-weight',type=float,default=.1);p.add_argument('--ema-decay',type=float,default=0.);p.add_argument('--flip-xy',action='store_true');p.add_argument('--hard-crop-weight',type=float,default=0.);p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--scan-weight-power',type=float,default=1.)
    p.add_argument('--coarse-guidance-checkpoint',type=Path);p.add_argument('--coarse-guidance-banks',type=Path);p.add_argument('--fine-guidance-scale',type=float,default=.75);p.add_argument('--coarse-guidance-scale',type=float,default=.5)
    p.add_argument('--aniso-guidance-checkpoint',type=Path);p.add_argument('--aniso-guidance-banks',type=Path);p.add_argument('--aniso-guidance-scale',type=float,default=.25)
    p.add_argument('--aniso-reference-checkpoint',type=Path,action='append',default=[]);p.add_argument('--aniso-reference-weights',type=float,nargs='+',default=[])
    p.add_argument('--fine-reference-checkpoint',type=Path,action='append',default=[]);p.add_argument('--fine-reference-scales',type=float,nargs='+',default=[]);p.add_argument('--fine-reference-target-batch',type=int,default=5)
    p.add_argument('--full-val-every',type=int,default=5);p.add_argument('--smoke',action='store_true');p.add_argument('--subset-json',type=Path)
    p.add_argument('--phase-only',action='store_true');p.add_argument('--context-only',action='store_true');p.add_argument('--context-penalty',type=float,default=0.);p.add_argument('--resume',action='store_true');p.add_argument('--initialize-from',type=Path);p.add_argument('--initialize-motion-from',type=Path);p.add_argument('--no-motion',action='store_true')
    p.add_argument('--teacher-banks',type=Path);p.add_argument('--teacher-weight',type=float,default=.02);p.add_argument('--teacher-joint-weight',type=float,default=.005);p.add_argument('--teacher-joint-fraction',type=float,default=.25)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/'train.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);(a.out/'train.pid').write_text(str(os.getpid()));main(a)
