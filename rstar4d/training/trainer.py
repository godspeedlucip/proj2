from __future__ import annotations
from collections import defaultdict, Counter
import contextlib
import copy
import csv
import hashlib
import json
import math
from pathlib import Path
import time
import traceback
import uuid
import torch
from torch.utils.data import DataLoader
from ..config import validate_train
from ..models import attach_pida, attach_stam, create_model, forward_volume, initialize_stage2, model_from_checkpoint
from ..models.pida_da import architecture as pida_architecture, is_pida_parameter
from ..data.contracts import validate_manifest, validate_split, snapshot
from ..data.sampling import PatchDataset, validation_samples
from ..utils.io import atomic_json, append_jsonl, read_json, canonical_hash, sha256, code_fingerprint, environment
from ..utils.seed import seed_all, rng_state, restore_rng
from .losses import compute_loss
from .prior_supervision import has_prior_supervision,prior_supervision_loss
from .checkpoint import atomic_save, checkpoint_alias, load_checkpoint
from .epoch_protocol import check_convergence, select_scans, validation_score


def select_device(name):
    device=torch.device(name)
    if device.type=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA requested but unavailable; select device=cpu explicitly')
    if device.type not in ('cpu','cuda'): raise ValueError('Only CPU/CUDA are supported')
    return device


def signature(config,data):
    algorithm=copy.deepcopy(config)
    for key in ['device','workers','pin_memory','log_every']: algorithm.pop(key,None)
    # The loaded SAM block travels with the checkpoint. Its old local path is provenance.
    algorithm['stam'].pop('sam_checkpoint', None)
    return canonical_hash({'config':algorithm,'data':data,'code':code_fingerprint()})


def _amp(device,enabled):
    return torch.cuda.amp.autocast(enabled=True) if device.type=='cuda' and enabled else contextlib.nullcontext()


def _loader(dataset,config,epoch,stage):
    generator=torch.Generator().manual_seed(config['seed']+100003*epoch+stage)
    return DataLoader(dataset,batch_size=1,shuffle=False,num_workers=config['workers'],
        pin_memory=config['pin_memory'],generator=generator,persistent_workers=False)


def reconstruction_statistics(cases, physical_peak, normalization_scale):
    peak = physical_peak / normalization_scale
    mse = {key: item['sse']/item['count'] for key,item in cases.items()}
    psnr = {key: 10*math.log10(peak**2/max(value,1e-20)) for key,value in mse.items()}
    return {'mse':sum(mse.values())/len(mse), 'psnr_db':sum(psnr.values())/len(psnr),
            'cases_mse':mse, 'cases_psnr':psnr}


def checkpoint_selection_score(history, validation_ids, metric):
    if metric == 'l1':
        return validation_score(history, validation_ids)
    by_scan = defaultdict(list)
    for row in history:
        for case, score in row['validation_cases_psnr'].items():
            by_scan[case].append(score)
    if set(by_scan) != set(validation_ids):
        raise ValueError('PSNR validation window is missing one or more scans')
    return -sum(sum(scores)/len(scores) for scores in by_scan.values())/len(by_scan)


def validate_model(model,records,config,stage,samples,device,cached_batches=None):
    data=PatchDataset(records,config,stage,0,len(samples),samples)
    cases=defaultdict(lambda:{'sum':0.,'sse':0.,'count':0,'animal_id':None})
    model.eval()
    with torch.no_grad():
        for batch in (cached_batches if cached_batches is not None else _loader(data,config,0,stage)):
            x=batch['input'].to(device); target=batch['target'].to(device); valid=batch['valid'].to(device)
            with _amp(device,config['amp']): pred=forward_volume(model,x)
            if not torch.isfinite(pred).all(): raise FloatingPointError(f'Nonfinite validation output: {batch["case_id"]}')
            item=cases[batch['case_id'][0]]
            residual=(pred.float()-target)[valid]
            item['sum']+=float(residual.abs().sum())
            item['sse']+=float(residual.square().sum())
            item['count']+=int(valid.sum()); item['animal_id']=batch['animal_id'][0]
    if not cases or any(v['count']==0 for v in cases.values()): raise ValueError('No valid validation voxels')
    case_values={k:v['sum']/v['count'] for k,v in cases.items()}
    animals=defaultdict(list)
    for k,v in cases.items(): animals[v['animal_id']].append(case_values[k])
    animal_values={k:sum(v)/len(v) for k,v in animals.items()}
    return {'l1':sum(case_values.values())/len(case_values),
        'animal_l1':sum(animal_values.values())/len(animal_values),'cases':case_values,'animals':animal_values,
        **reconstruction_statistics(cases,config['loss']['window'][1]-config['loss']['window'][0],config['normalization']['scale'])}


def _write_metrics_csv(path,row):
    keys=['epoch','stage','steps','train_l1','train_total','validation_l1','validation_animal_l1','lr','seconds','peak_allocated_gib','skipped_ssim','train_mse','validation_mse','validation_psnr_db']
    exists=path.exists()
    with path.open('a',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=keys)
        if not exists: writer.writeheader()
        writer.writerow({k:row[k] for k in keys})


def make_optimizer(model, config, backbone_frozen=False):
    block = getattr(model, 'stam', None)
    da = getattr(model, 'pida_da', None)
    if da is not None and da.fusion == 'residual':
        model.requires_grad_(False)
        da.requires_grad_(True)
        parameters = [{'name': 'pida_da', 'params': list(da.parameters())}]
    elif block is None:
        parameters = [p for p in model.parameters() if p.requires_grad]
    else:
        backbone = list(_backbone(model))
        for param in backbone:
            param.requires_grad_(not backbone_frozen)
        freeze_host = config['stam'].get('freeze_during_pida_warmup',False)
        if freeze_host:
            for name,param in block.named_parameters():
                param.requires_grad_(not backbone_frozen and not name.startswith('sam.'))
        stam_group={'name': 'stam', 'params': [p for p in block.parameters() if p.requires_grad],
                    'lr': config['learning_rate']*config['stam'].get('lr_ratio',1.)}
        parameters = [] if freeze_host else [stam_group]
        if da is not None:
            parameters.append({'name': 'pida_da', 'params': [
                p for name, p in model.named_parameters() if is_pida_parameter(name)],
                'lr': config['learning_rate']*config['pida_da'].get('lr_ratio',1.)})
        if freeze_host and not backbone_frozen:
            parameters.append(stam_group)
        if not backbone_frozen:
            parameters.append({'name': 'backbone', 'params': backbone,
                               'lr': config['learning_rate'] * config['stam']['backbone_lr_ratio']})
    return torch.optim.Adam(parameters, lr=config['learning_rate'], betas=tuple(config['betas']),
                            weight_decay=config['weight_decay'])


def _backbone(model):
    return (p for name, p in model.named_parameters() if not name.startswith('stam.') and not is_pida_parameter(name))


def make_scheduler(optimizer, config, total_epochs, stage):
    if config['scheduler']=='multistep':
        return torch.optim.lr_scheduler.MultiStepLR(optimizer,milestones=config['milestones'][str(stage)],gamma=config['gamma'])
    if config['scheduler']=='poly':
        # nnU-Net uses initial_lr * (1 - current_epoch / num_epochs)^0.9.
        # PyTorch PolynomialLR implements the same curve independently for
        # each optimizer group, so hot-start group LR ratios are preserved.
        return torch.optim.lr_scheduler.PolynomialLR(optimizer,total_iters=total_epochs,power=config['poly_power'])
    return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=total_epochs,eta_min=config['min_lr'])


def _unfreeze_backbone(model, optimizer, scheduler, config):
    def add_group(name,parameters,ratio):
        for param in parameters:param.requires_grad_(True)
        base_lr=config['learning_rate']*ratio
        if config['scheduler']=='cosine':
            factor=(1.+math.cos(math.pi*scheduler.last_epoch/scheduler.T_max))/2.
            lr=scheduler.eta_min+(base_lr-scheduler.eta_min)*factor
        elif config['scheduler']=='poly':
            factor=(1.-min(scheduler.last_epoch,scheduler.total_iters)/scheduler.total_iters)**scheduler.power
            lr=base_lr*factor
        else:
            lr=base_lr*optimizer.param_groups[0]['lr']/scheduler.base_lrs[0]
        optimizer.add_param_group({'name':name,'params':parameters,'lr':lr,'initial_lr':base_lr})
        scheduler.base_lrs.append(base_lr)
        scheduler._last_lr.append(lr)
    if config['stam'].get('freeze_during_pida_warmup',False) and 'stam' not in _group_names(optimizer):
        add_group('stam',[p for n,p in model.stam.named_parameters() if not n.startswith('sam.')],config['stam'].get('lr_ratio',1.))
    add_group('backbone',list(_backbone(model)),config['stam']['backbone_lr_ratio'])


def _group_names(optimizer):
    return [group['name'] for group in optimizer.param_groups]


def _validate_stage2_source(value, config, rows, data, paired=False):
    source = 'Parent STAM' if paired else 'Original Stage II initialization'
    expected = {'stage': 2, 'model_profile': config['model_profile'], 'normalization': config['normalization']}
    for key in ('intensity_domain', 'calibration_application'):
        expected[key] = rows[0]['metadata'][key]
    for key, target in expected.items():
        if value.get(key) != target:
            raise ValueError(f'{source} {key} missing or incompatible')
    if value.get('split') is None or validate_split(rows, value['split']) != data['split']:
        raise ValueError(f'{source} split missing or incompatible')
    if value.get('data_snapshot', None if paired else data) != data:
        raise ValueError(f'{source} data_snapshot missing or incompatible')
    topologies = sorted({row['metadata']['temporal_topology'] for row in rows})
    known_topologies = value.get('temporal_topologies', topologies if 'data_snapshot' in value else None)
    if known_topologies != topologies:
        raise ValueError(f'{source} temporal_topologies differ')
    if paired:
        stam = value.get('stam') or {}
        if stam.get('architecture', {}).get('mode') != 'joint':
            raise ValueError('Parent STAM architecture must use stam.mode=joint')
        if value.get('pida_da', {}).get('enabled', False):
            raise ValueError('Parent STAM checkpoint already contains PIDA DA')
    elif value.get('stam') is not None:
        raise ValueError('STAM requires original Stage II initialization weights')


def _historical_best(path, saved):
    if not path.is_file():
        raise ValueError('Training checkpoint requires its historical best.pt')
    best = load_checkpoint(path)
    if (best.get('run_id') != saved.get('run_id') or best['signature'] != saved['signature']
            or best['best'] != saved['best'] or best['completed_epoch'] > saved['completed_epoch']):
        raise ValueError('best/last checkpoint lineage mismatch')
    return best


def _fork_prefix(path, saved, config, data, stage):
    path = Path(path).resolve()
    if path.name != 'last.pt' or stage != 2 or saved['stage'] != 2:
        raise ValueError('Fork requires a Stage II last.pt and its adjacent best.pt')
    source_stam = saved.get('stam', {})
    target_stam = config['stam']
    if (source_stam.get('architecture', {}).get('mode') != target_stam['mode']
            or target_stam['mode'] == 'off'):
        raise ValueError('Fork source and target STAM modes must match')
    if (not source_stam.get('backbone_frozen') or source_stam.get('param_groups') != ['stam']
            or target_stam['train_policy'] not in ('frozen', 'joint_after_warmup')):
        raise ValueError('Fork needs a frozen STAM prefix and a frozen or warmup target policy')
    boundary = saved['completed_epoch']
    if not 1 <= boundary < config['epochs']['2'] or saved['next_epoch'] != boundary + 1:
        raise ValueError('Fork checkpoint is outside the target training budget')
    if target_stam['train_policy'] == 'joint_after_warmup' and boundary != target_stam['warmup_epochs']:
        raise ValueError('Fork must start at the end of the target warmup')
    if saved['data_snapshot'] != data:
        raise ValueError('Fork parent data snapshot differs')
    source_config = validate_train(saved['config'], stage)
    if signature(source_config, data) != saved['signature']:
        raise ValueError('Fork parent configuration or implementation changed')
    source_config['stam'].update(train_policy=target_stam['train_policy'],
                                 warmup_epochs=target_stam['warmup_epochs'])
    if signature(source_config, data) != signature(config, data):
        raise ValueError('Fork target algorithm or STAM setup differs from the parent')
    return _historical_best(path.with_name('best.pt'), saved), sha256(path)


def train(config, manifest, split, run_dir, stage, resume=None, init=None, stop_after_epoch=None, fork_from=None):
    """Train one stage; resume is guaranteed at completed epoch boundaries only."""
    config=validate_train(config, stage); run_dir=Path(run_dir).resolve()
    if stage not in (1,2): raise ValueError('stage must be 1 or 2')
    if sum(value is not None for value in (resume, init, fork_from)) > 1:
        raise ValueError('resume, fork-from and initialization are mutually exclusive')
    stam_config = config['stam']
    pida_config = config['pida_da']
    pida_only = pida_config['train_policy'] == 'pida_only'
    pida_structure = pida_architecture(pida_config)
    protocol = config['epoch_protocol']
    scan_fraction = protocol['scan_fraction']
    archive_epochs = protocol['archive_epochs']
    stop_at_convergence = protocol['stop_at_convergence']
    paired = bool(init and init.get('kind') == 'stam')
    if paired and (stage != 2 or stam_config['mode'] != 'joint'):
        raise ValueError('--init-from-stam requires Stage II and stam.mode=joint')
    if pida_config['enabled'] and not (paired or resume):
        raise ValueError('PIDA DA training requires --init-from-stam or --resume')
    enabled = stam_config['mode'] != 'off'
    saved = load_checkpoint(resume or fork_from) if resume or fork_from else None
    if saved and saved['stage']!=stage: raise ValueError('Checkpoint stage mismatch')
    if resume:
        # Migration is supported by moving/copying the whole run, never by injecting
        # one checkpoint into an unrelated destination or losing its historical best.
        if Path(resume).resolve()!=run_dir/'checkpoints/last.pt':
            raise ValueError('Resume requires this run directory\'s checkpoints/last.pt; migrate the entire run directory or use a warm start')
        identity_path=run_dir/'run_identity.json'
        if not identity_path.is_file() or read_json(identity_path).get('run_id')!=saved.get('run_id'):
            raise ValueError('Resume run ownership mismatch/missing run identity')
        _historical_best(run_dir/'checkpoints/best.pt', saved)
        run_id=saved['run_id']
    else: run_id=str(uuid.uuid4())
    if not resume and run_dir.exists() and any(run_dir.iterdir()): raise FileExistsError('Training directory is nonempty; use resume or a new run')
    verified_manifest = Path(manifest).with_name('verified_pairs.json') if protocol['use_verified_manifest'] else None
    rows=validate_manifest(manifest,split,require_target=True,verified=verified_manifest)
    split=validate_split(rows,split)
    training=[r for r in rows if str(r['animal_id']) in split['train']]
    validation=[r for r in rows if str(r['animal_id']) in split['val']]
    if not training or not validation: raise ValueError('Training and validation animals/cases are both required')
    data=snapshot(rows,split); sig=signature(config,data)
    if resume:
        if saved.get('pida_da', {'enabled': False}) != pida_structure:
            raise ValueError('Resume rejected: pida_da architecture mismatch')
        if saved['data_snapshot'] != data:
            raise ValueError('Resume rejected: data_snapshot or split differs')
        if saved['signature'] != sig:
            raise ValueError('Resume rejected: algorithm/config or implementation changed; use an explicit warm start')
    parent_hash = saved.get('parent_checkpoint_sha256') if saved else None
    if fork_from:
        parent_best, parent_hash = _fork_prefix(fork_from, saved, config, data, stage)
    if enabled and rows[0]['metadata']['normalization'] != config['normalization']:
        raise ValueError('STAM training config and data normalization differ')
    device=select_device(config['device']); seed_all(config['seed'],config['deterministic'],config['threads'])
    initialization={'kind':'random','source_stage':None,'sha256':None}
    sam_source = None
    if saved:
        saved_stam = saved.get('stam')
        if bool(saved_stam) != enabled or (enabled and saved_stam['architecture']['mode'] != stam_config['mode']):
            raise ValueError('Training checkpoint STAM architecture mismatch')
        if enabled:
            sam_source = saved_stam['sam_source']
        model = model_from_checkpoint(saved)
        initialization=saved['initialization']
    elif paired:
        value = load_checkpoint(init['path'], require_training=False)
        _validate_stage2_source(value, config, rows, data, paired=True)
        try:
            model = model_from_checkpoint(value)
        except RuntimeError as exc:
            raise ValueError(f'Parent STAM state_dict failed strict loading: {exc}') from exc
        model.stam.z_chunk_size = stam_config['z_chunk_size']
        model.stam.activation_checkpointing = stam_config['activation_checkpointing']
        sam_source = value['stam'].get('sam_source')
        parent_hash = sha256(init['path'])
        initialization = {'kind': 'stam_warm_start', 'source_stage': 2, 'sha256': parent_hash,
                          'source_run_id': value.get('run_id'), 'source_train_policy': value['stam'].get('train_policy'),
                          'path': str(Path(init['path']).resolve())}
        attach_pida(model, pida_config)
        del value
    else:
        model=create_model(stage,config['model_profile'])
        if (enabled or (stage == 2 and (config['stage2_start_epoch'] != 1 or config['stage2_include_initial']))) and (
                not init or init['source_stage'] != 2):
            raise ValueError('This configuration requires --init-from-stage2 with original Stage II weights')
        if init is None and stage==1 and config['init_weights']: init={'path':config['init_weights'],'source_stage':1}
        if init:
            value=torch.load(init['path'],map_location='cpu',weights_only=True)
            state=value.get('state_dict',value)
            source_stage=int(init['source_stage'])
            if 'stage' in value and value['stage']!=source_stage: raise ValueError('Initialization stage metadata mismatch')
            if stage==1 and source_stage!=1: raise ValueError('Stage I requires Stage I initialization')
            if enabled or (stage == 2 and (config['stage2_start_epoch'] != 1 or config['stage2_include_initial'])):
                _validate_stage2_source(value, config, rows, data)
            if stage==2 and source_stage==1: initialize_stage2(model,state)
            else: model.load_state_dict(state,strict=True)
            initialization={'kind':'stage_transfer' if stage==2 and source_stage==1 else 'warm_start',
                'source_stage':source_stage,'sha256':sha256(init['path']),'path':str(Path(init['path']).resolve())}
        elif stage==2: raise ValueError('Stage II needs init-from-stage1, init-from-stage2, or resume')
        if enabled:
            sam_source = attach_stam(model, stam_config, load_sam=True)
    model.to(device)
    policy = stam_config['train_policy']
    warmup = stam_config['warmup_epochs']
    prefix_epoch = warmup if policy == 'joint_after_warmup' else 10
    backbone_frozen = enabled and (pida_only or policy == 'frozen' or (
        policy == 'joint_after_warmup' and (not saved or saved['completed_epoch'] <= warmup)))
    optimizer = make_optimizer(model, config, backbone_frozen)
    if enabled and saved:
        names = _group_names(optimizer)
        if (saved_stam['backbone_frozen'] != backbone_frozen or saved_stam['param_groups'] != names
                or [group.get('name') for group in saved['optimizer']['param_groups']] != names
                or (resume and saved_stam['train_policy'] != policy)):
            raise ValueError('Training checkpoint has incompatible STAM optimizer groups or freeze state')
    total_epochs=config['epochs'][str(stage)]
    scheduler=make_scheduler(optimizer,config,total_epochs,stage)
    scaler=torch.cuda.amp.GradScaler(enabled=device.type=='cuda' and config['amp'])
    start_epoch=config['stage2_start_epoch'] if stage == 2 else 1
    step=0; best=math.inf
    if saved:
        optimizer.load_state_dict(saved['optimizer'])
        scheduler_state=copy.deepcopy(saved['scheduler'])
        if config['scheduler']=='multistep': scheduler_state['milestones']=Counter(scheduler_state['milestones'])
        scheduler.load_state_dict(scheduler_state); scaler.load_state_dict(saved['scaler'])
        start_epoch=saved['next_epoch']; step=saved['step']; best=saved['best']; restore_rng(saved['rng'])
    elif start_epoch > 1:
        # Position a fresh optimizer at the matching absolute epoch without fictitious updates.
        scheduler.last_epoch = start_epoch - 1
        rates = scheduler._get_closed_form_lr()
        scheduler._last_lr = rates
        for group, rate in zip(optimizer.param_groups, rates):
            group['lr'] = rate
    run_dir.mkdir(parents=True,exist_ok=True); ckdir=run_dir/'checkpoints'; ckdir.mkdir(exist_ok=True)
    identity = {'run_id':run_id, 'stage':stage, 'signature':sig}
    if parent_hash is not None:
        identity['parent_checkpoint_sha256'] = parent_hash
    atomic_json(run_dir/'run_identity.json',identity)
    samples=(saved['validation_samples'] if saved else validation_samples(validation,config,stage))
    validation_ids = [row['case_id'] for row in validation]
    epoch_history = list(saved.get('epoch_history', [])) if saved else []
    best_epoch = saved.get('best_epoch') if saved else None
    converged = bool(epoch_history and (epoch_history[-1].get('convergence') or {}).get('converged'))
    # Validation sample identity is part of the checkpoint, including patch shapes/origins.
    atomic_json(run_dir/'resolved_config.json',config); atomic_json(run_dir/'data_snapshot.json',data)
    atomic_json(run_dir/'split.json',split); atomic_json(run_dir/'validation_samples.json',samples)
    atomic_json(run_dir/'environment.json',environment())
    if fork_from:
        for payload, name in ((parent_best, 'best.pt'), (saved, 'last.pt')):
            updated = dict(payload, run_id=run_id, signature=sig, config=config, stage_complete=False,
                           manifest=str(Path(manifest).resolve()), parent_checkpoint_sha256=parent_hash,
                           stam=dict(payload['stam'], train_policy=policy, warmup_epochs=warmup))
            atomic_save(ckdir/name, updated)
    if start_epoch>total_epochs:
        return {'stage':stage,'complete':True,'checkpoint':str(ckdir/'best.pt'),'last':str(ckdir/'last.pt'),'epochs':total_epochs}
    length=config['steps_per_epoch'][str(stage)] or (sum(r['shape'][1] for r in training) if stage==1 else 15*len(training))
    if length<1: raise ValueError('Empty training epoch')
    final_epoch=total_epochs if stop_after_epoch is None else min(total_epochs,int(stop_after_epoch))
    if final_epoch < start_epoch:
        raise ValueError('stop-after-epoch is before the next scheduled epoch')
    loss_config={**config['loss'],'normalization_scale':config['normalization']['scale'],'normalization_offset':config['normalization']['offset']}
    auxiliary_enabled=has_prior_supervision(loss_config)
    if enabled:
        from ..models.stam import architecture

    prior_modes = {row['case_id']: row['metadata'].get('prior_mode', 'unspecified') for row in rows}

    def checkpoint_payload(epoch):
        payload={'schema_version':1,'checkpoint_kind':'training','run_id':run_id,'state_dict':model.state_dict(),'stage':stage,
            'model_profile':config['model_profile'],'completed_epoch':epoch,'next_epoch':epoch+1,'step':step,
            'stage_complete':converged or epoch==total_epochs,'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),
            'scaler':scaler.state_dict(),'best':best,'rng':rng_state(),'config':config,'signature':sig,
            'data_snapshot':data,'validation_samples':samples,'initialization':initialization,
            'manifest':str(Path(manifest).resolve()),'split':split,'environment':environment(),
            'code_fingerprint':code_fingerprint(),'normalization':config['normalization'],
            'intensity_domain':rows[0]['metadata']['intensity_domain'],'calibration_application':rows[0]['metadata']['calibration_application'],
            'temporal_topologies':sorted({row['metadata']['temporal_topology'] for row in rows})}
        if enabled:
            payload['stam'] = {'architecture': architecture(stam_config['mode']), 'train_policy': policy,
                               'warmup_epochs': warmup, 'backbone_frozen': backbone_frozen, 'sam_frozen': True,
                               'param_groups': _group_names(optimizer), 'sam_source': sam_source}
            payload['pida_da'] = pida_structure
            payload['prior_modes'] = prior_modes
            payload['parent_checkpoint_sha256'] = parent_hash
        if archive_epochs or scan_fraction < 1 or stop_at_convergence or config['selection_metric']=='psnr':
            payload.update(epoch_history=epoch_history, best_epoch=best_epoch)
        return payload

    try:
        # Fixed validation crops are identical across epochs; cache only these
        # held-out inputs in host RAM (not training data or model outputs).
        fixed_val = None
        if pida_config.get('version') in (2,3,4,5,6,7) and scan_fraction==1:
            fixed_val = list(_loader(PatchDataset(validation,config,stage,0,len(samples),samples),config,0,stage))
        if not saved and stage == 2 and config['stage2_include_initial']:
            initial = validate_model(model,validation,config,stage,samples,device,cached_batches=fixed_val)
            best = -initial['psnr_db'] if config['selection_metric']=='psnr' else initial['l1']
            best_epoch = start_epoch-1
            atomic_save(ckdir/'best.pt', checkpoint_payload(start_epoch - 1))
            append_jsonl(run_dir/'train.jsonl', {'event': 'initial_validation', 'epoch': start_epoch - 1,
                                               'validation_l1': initial['l1'], 'validation_psnr_db': initial['psnr_db']})
        for epoch in range(start_epoch,final_epoch+1):
            if converged:
                break
            begin=time.perf_counter(); model.train()
            if enabled and not pida_only and backbone_frozen and policy == 'joint_after_warmup' and epoch == warmup + 1:
                _unfreeze_backbone(model, optimizer, scheduler, config)
                backbone_frozen = False
            rates_used = {group['name']: group['lr'] for group in optimizer.param_groups} if enabled else None
            if device.type=='cuda': torch.cuda.reset_peak_memory_stats(device)
            train_rows, val_rows, val_samples = training, validation, samples
            cycle_size = 1
            epoch_length = length
            if scan_fraction < 1:
                train_rows, _ = select_scans(training, scan_fraction, epoch, config['seed'])
                val_rows, cycle_size = select_scans(validation, scan_fraction, epoch, config['seed'], validation=True)
                selected = {row['case_id'] for row in val_rows}
                val_samples = [sample for sample in samples if sample['case_id'] in selected]
                if not config['steps_per_epoch'][str(stage)]:
                    epoch_length = (sum(r['shape'][1] for r in train_rows) if stage==1 else 15*len(train_rows))
                append_jsonl(run_dir/'train.jsonl', {'event':'epoch_start','epoch':epoch,'steps':step,
                    'train_scans':[row['case_id'] for row in train_rows],
                    'validation_scans':sorted(selected),'train_patches':epoch_length,'validation_patches':len(val_samples)})
            dataset=PatchDataset(train_rows,config,stage,epoch,epoch_length,balanced_cases=scan_fraction < 1 or (pida_config.get('version') in (2,3,4,5,6,7) and epoch_length>=len(train_rows)))
            loader=_loader(dataset,config,epoch,stage)
            total_loss=0.; total_l1=0.; total_mse=0.; skipped=0; valid_ratios=[]; amp_overflows=0; epoch_updates=0; shape_counts=Counter(); animal_counts=Counter()
            optimizer.zero_grad(set_to_none=True)
            prior_totals=defaultdict(float)
            draw_hash = hashlib.sha256() if initialization['kind'] == 'stam_warm_start' else None
            for index,batch in enumerate(loader):
                x=batch['input'].to(device); target=batch['target'].to(device); valid=batch['valid'].to(device)
                shape_counts['x'.join(map(str,x.shape[2:]))]+=1; animal_counts[batch['animal_id'][0]]+=1
                if draw_hash is not None:
                    draw = [batch['case_id'][0], batch['origin'][0].tolist(), list(x.shape[2:])]
                    draw_hash.update((json.dumps(draw) + '\n').encode('utf-8'))
                with _amp(device,config['amp']):
                    if auxiliary_enabled: pred,aux=forward_volume(model,x,return_aux=True)
                    else: pred=forward_volume(model,x)
                loss=compute_loss(pred,target,valid,stage,loss_config)
                prior_log={}
                if auxiliary_enabled:
                    supervision=prior_supervision_loss(aux,x[:,1:2],target,valid,loss_config)
                    loss['total']=loss['total']+supervision['total']
                    for key,value in supervision.items():
                        name='prior_supervision_total' if key=='total' else 'prior_'+key
                        prior_log[name]=float(value.detach());prior_totals[name]+=prior_log[name]
                    del aux,supervision
                if not torch.isfinite(loss['total']): raise FloatingPointError(f'Nonfinite loss at {batch["case_id"]}, epoch={epoch}, draw={index}')
                # Average over the actual size of each accumulation group, including the final short group.
                group_start=(index//config['accumulation'])*config['accumulation']
                group_size=min(config['accumulation'],epoch_length-group_start)
                scaler.scale(loss['total']/group_size).backward()
                if (index+1)%config['accumulation']==0 or index+1==epoch_length:
                    scaler.unscale_(optimizer)
                    finite_gradients=all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
                    if not finite_gradients and not scaler.is_enabled():
                        raise FloatingPointError(f'Nonfinite fp32 gradient at {batch["case_id"]}')
                    if finite_gradients and config['clip_grad'] is not None: torch.nn.utils.clip_grad_norm_(model.parameters(),config['clip_grad'])
                    previous_scale=scaler.get_scale()
                    scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True)
                    if finite_gradients: step+=1; epoch_updates+=1
                    else:
                        # Match the public GradScaler behavior: skip the overflowing update,
                        # reduce the scale, and explicitly record it. Never save a zero-update epoch.
                        amp_overflows+=1
                        append_jsonl(run_dir/'train.jsonl',{'event':'amp_overflow','epoch':epoch,'draw':index,
                            'case_id':batch['case_id'][0],'scale_before':previous_scale,'scale_after':scaler.get_scale()})
                total_loss+=float(loss['total'].detach()); total_l1+=float(loss['l1'].detach()); total_mse+=float(loss['mse'].detach()); skipped+=int(loss['skipped_ssim'])
                valid_ratios.append(float(valid.float().mean()))
                if (index+1)%config['log_every']==0 or index+1==epoch_length:
                    append_jsonl(run_dir/'train.jsonl',{'event':'batch','epoch':epoch,'stage':stage,'draw':index,'step':step,
                        'case_id':batch['case_id'][0],'shape':list(x.shape),'l1':float(loss['l1'].detach()),
                        'total':float(loss['total'].detach()),'valid_fraction':valid_ratios[-1],'skipped_ssim':loss['skipped_ssim'],**prior_log})
            if skipped==epoch_length and loss_config['kind']!='l1' and loss_config['ssim_weight']>0:
                raise ValueError('No valid SSIM windows during entire epoch; change explicit patch/mask/loss configuration')
            if epoch_updates==0: raise FloatingPointError('No optimizer updates in epoch: AMP overflow calibration exhausted the tiny epoch; use more draws or explicit fp32')
            evaluation=validate_model(model,val_rows,config,stage,val_samples,device,cached_batches=fixed_val)
            lr_used=optimizer.param_groups[0]['lr']; scheduler.step()
            entry={'event':'epoch','epoch':epoch,'stage':stage,'steps':step,'train_l1':total_l1/epoch_length,
                'train_total':total_loss/epoch_length,'train_mse':total_mse/epoch_length,'validation_mse':evaluation['mse'],
                'validation_psnr_db':evaluation['psnr_db'],'validation_cases_psnr':evaluation['cases_psnr'],'validation_l1':evaluation['l1'],'validation_animal_l1':evaluation['animal_l1'],
                'lr':lr_used,'next_lr':optimizer.param_groups[0]['lr'],'seconds':time.perf_counter()-begin,
                'peak_allocated_gib':torch.cuda.max_memory_allocated(device)/1024**3 if device.type=='cuda' else 0.,
                'skipped_ssim':skipped,'amp_overflows':amp_overflows,'optimizer_updates':epoch_updates,
                'sample_count':epoch_length,'shape_counts_tzyx':dict(shape_counts),'animal_draw_counts':dict(animal_counts),
                'valid_fraction':sum(valid_ratios)/len(valid_ratios),'validation_cases':evaluation['cases']}
            if auxiliary_enabled:
                entry.update({f'train_{name}':value/epoch_length for name,value in prior_totals.items()})
            if scan_fraction < 1:
                entry['train_scans'] = [row['case_id'] for row in train_rows]
                entry['validation_sample_count'] = len(val_samples)
            if enabled:
                entry.update(group_lrs=rates_used, next_group_lrs={group['name']: group['lr'] for group in optimizer.param_groups},
                             backbone_frozen=backbone_frozen)
            if draw_hash is not None:
                entry['sample_sequence_sha256'] = draw_hash.hexdigest()
            if archive_epochs or scan_fraction < 1 or stop_at_convergence or config['selection_metric']=='psnr':
                epoch_history.append(entry)
            selection_score = -evaluation['psnr_db'] if config['selection_metric']=='psnr' else evaluation['l1']
            if scan_fraction < 1:
                selection_score = None
                if epoch % cycle_size == 0 and len(epoch_history) >= cycle_size:
                    selection_score = checkpoint_selection_score(epoch_history[-cycle_size:], validation_ids, config['selection_metric'])
                    key = 'validation_cycle_psnr_db' if config['selection_metric']=='psnr' else 'validation_cycle_l1'
                    entry[key] = -selection_score if config['selection_metric']=='psnr' else selection_score
            improved = selection_score is not None and selection_score < best
            if improved:
                best, best_epoch = selection_score, epoch
            elif scan_fraction < 1 and best_epoch is None:
                # Keep a resumable checkpoint before the first full validation cycle.
                improved, best_epoch = True, epoch
            if stop_at_convergence:
                entry['convergence'] = check_convergence(epoch_history, validation_ids, cycle_size)
                converged = bool((entry['convergence'] or {}).get('converged'))
            payload = checkpoint_payload(epoch)
            if archive_epochs:
                archive = ckdir/'epochs'/f'epoch_{epoch:04d}.pt'
                atomic_save(archive, payload)
                if improved:
                    checkpoint_alias(archive, ckdir/'best.pt')
                checkpoint_alias(archive, ckdir/'last.pt')
            else:
                if improved: atomic_save(ckdir/'best.pt',payload)
                atomic_save(ckdir/'last.pt',payload)
            if enabled and not pida_config['enabled'] and backbone_frozen and epoch == prefix_epoch:
                warmup_dir = ckdir/'warmup'
                atomic_save(warmup_dir/'best.pt', _historical_best(ckdir/'best.pt', payload))
                atomic_save(warmup_dir/'last.pt', payload)
            append_jsonl(run_dir/'train.jsonl',entry); _write_metrics_csv(run_dir/'metrics.csv',entry)
            print(json.dumps(entry,ensure_ascii=False),flush=True)
        if converged:
            final_epoch = epoch_history[-1]['epoch']
        complete = converged or final_epoch==total_epochs
        status = {'stage':stage,'completed_epoch':final_epoch,'complete':complete}
        if stop_at_convergence:
            status['converged'] = converged
        atomic_json(run_dir/'status.json',status)
    except Exception as exc:
        atomic_json(run_dir/'error.json',{'error':str(exc),'traceback':traceback.format_exc(),'stage':stage})
        raise
    return {'stage':stage,'complete':complete,'checkpoint':str(ckdir/'best.pt'),'last':str(ckdir/'last.pt'),'epochs':final_epoch}
