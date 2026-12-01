from __future__ import annotations
import copy
import math
from pathlib import Path
import yaml
from .utils.io import resolve


def train_defaults():
    return {'seed':2026,'device':'cuda','workers':0,'pin_memory':False,'log_every':10,'threads':4,
        'deterministic':False,'amp':True,'model_profile':'official_v1',
        'epochs':{'1':60,'2':30},'learning_rate':.00015,'milestones':{'1':[20,30,40],'2':[10,20,25]},
        'gamma':.5,'scheduler':'multistep','poly_power':.9,'min_lr':.00001,'betas':[.9,.999],'weight_decay':0.,
        'loss':{'kind':'public_code','ssim_weight':.1,'window':[0.,.05],'l1_weight':1.,'mse_weight':0.,
                'prior_gate_weight':0.,'prior_flow_weight':0.,'prior_warp_weight':0.,'prior_common_weight':0.,'prior_phase_weight':0.,'prior_block':[4,16,16],'prior_shift':4,'prior_z_shift':2,'prior_gate_target':'ideal_shift'},
        'selection_metric':'l1',
        'normalization':{'scale':.02,'offset':0.},
        'stage1_patch':[1,256,256],'stage2_patches':[[16,128,128],[32,96,96],[64,64,64]],
        'steps_per_epoch':{'1':0,'2':0},'validation_samples_per_case':1,
        'small_volume':'error','min_valid_fraction':.5,'max_attempts':32,
        'accumulation':1,'clip_grad':None,'temporal_roll':False,'init_weights':None,
        'stam':{'mode':'off','train_policy':'frozen','sam_checkpoint':None,
                'warmup_epochs':10,'lr_ratio':1.,'backbone_lr_ratio':.1,'z_chunk_size':1,'activation_checkpointing':True,'freeze_during_pida_warmup':False},
        'pida_da':{'enabled':False,'query_chunk_size':256,'plane_batch_size':4,'train_policy':'stam',
                   'version':1,'temperature':12.,'lr_ratio':1.},
        'epoch_protocol':{'scan_fraction':1.,'archive_epochs':False,'stop_at_convergence':False,
                          'use_verified_manifest':False},
        'stage2_start_epoch':1,'stage2_include_initial':False}


def simulation_defaults():
    return {'profile':'pig_tigre_v1','settings_root':None,'settings_csv':None,'cycle_csv':None,
        'calibration':{'mode':'none','csv':None,'root':None},'settings':{},'view_batch':64,
        'noise':{'kind':'none','photons':50000.},'seed':2026,'prior_mode':'phase_weighted_fdk',
        'save_projections':True,'full_object_fov':False,'limit':None,'case_ids':[]}


def metric_defaults():
    return {'window':[0.,.05],'ssim_window':11,'sigma':1.5,'roi_labels':{},'projection':False}


def merge_strict(defaults,values,path=''):
    result=copy.deepcopy(defaults)
    for key,value in values.items():
        key=str(key)
        if key not in defaults: raise ValueError(f'Unknown configuration field: {path}{key}')
        if isinstance(defaults[key],dict) and defaults[key]:
            if not isinstance(value,dict): raise ValueError(f'{path}{key} must be a mapping')
            result[key]=merge_strict(defaults[key],value,path+key+'.')
        else: result[key]=copy.deepcopy(value)
    return result


def validate_train(cfg, stage=None):
    cfg=merge_strict(train_defaults(),cfg)
    if cfg['model_profile'] not in ('official_v1','pig_ordered_v1'): raise ValueError('Unknown model profile')
    if cfg['loss']['kind'] not in ('public_code','l1','physical_ssim'): raise ValueError('Unknown loss kind')
    if cfg['selection_metric'] not in ('l1','psnr'): raise ValueError('Unknown selection metric')
    if any(not math.isfinite(cfg['loss'][k]) or cfg['loss'][k]<0 for k in ('l1_weight','mse_weight','ssim_weight','prior_gate_weight','prior_flow_weight','prior_warp_weight','prior_common_weight','prior_phase_weight')): raise ValueError('Invalid loss weights')
    if len(cfg['loss']['prior_block'])!=3 or any(type(v) is not int or v<1 for v in cfg['loss']['prior_block']) or any(type(cfg['loss'][k]) is not int or cfg['loss'][k]<0 for k in ('prior_shift','prior_z_shift')):
        raise ValueError('Invalid prior supervision block/shift')
    if cfg['loss']['prior_gate_target'] not in ('ideal_shift','current_warp'):
        raise ValueError('Invalid prior gate supervision target')
    if any(cfg['loss'][k]>0 for k in ('prior_gate_weight','prior_flow_weight','prior_warp_weight')) and (stage not in (None,2) or not cfg['pida_da']['enabled'] or cfg['pida_da']['version'] not in (4,5,6,7)):
        raise ValueError('Prior supervision requires PIDA v4/v5/v6/v7 Stage II')
    if any(cfg['loss'][k]>0 for k in ('prior_common_weight','prior_phase_weight')) and (stage not in (None,2) or not cfg['pida_da']['enabled'] or cfg['pida_da']['version'] not in (6,7)):
        raise ValueError('Native residual supervision requires PIDA v6/v7 Stage II')
    if cfg['scheduler'] not in ('multistep','cosine','poly'): raise ValueError('Unknown scheduler')
    if not math.isfinite(cfg['poly_power']) or cfg['poly_power'] <= 0: raise ValueError('poly_power must be positive')
    if cfg['small_volume'] not in ('error','pad'): raise ValueError('small_volume must be error or pad')
    if cfg['workers']<0 or cfg['threads']<1 or cfg['accumulation']<1: raise ValueError('Invalid worker/thread/accumulation count')
    if cfg['normalization']['scale']<=0 or cfg['learning_rate']<=0: raise ValueError('scale and learning_rate must be positive')
    if not 0<cfg['min_valid_fraction']<=1 or cfg['max_attempts']<1: raise ValueError('Invalid validity sampling limits')
    if cfg['validation_samples_per_case']<1: raise ValueError('validation_samples_per_case must be positive')
    if len(cfg['betas'])!=2 or any(not 0<=v<1 for v in cfg['betas']): raise ValueError('Invalid Adam betas')
    for stage_key in ['1','2']:
        if cfg['epochs'][stage_key]<1 or cfg['steps_per_epoch'][stage_key]<0: raise ValueError('Invalid epoch count')
        m=cfg['milestones'][stage_key]
        if m!=sorted(set(m)) or any(v<1 for v in m): raise ValueError('Milestones must be unique increasing positive integers')
    if cfg['stage1_patch'][0]!=1: raise ValueError('Stage I patch Z must be 1')
    for patch in [cfg['stage1_patch']]+cfg['stage2_patches']:
        if len(patch)!=3 or any(not isinstance(v,int) or v<1 for v in patch): raise ValueError('Invalid patch shape')
    if not cfg['stage2_patches']: raise ValueError('No Stage II patches')
    stam = cfg['stam']
    if not math.isfinite(stam['lr_ratio']) or stam['lr_ratio'] <= 0: raise ValueError('Invalid STAM LR ratio')
    if stam['mode'] not in ('off', 'temporal_only', 'joint'):
        raise ValueError('Unknown stam.mode')
    if stam['mode'] != 'off' and stage == 1:
        raise ValueError('STAM is supported only in Stage II')
    if stam['train_policy'] not in ('frozen', 'joint', 'joint_after_warmup'):
        raise ValueError('Unknown stam.train_policy')
    if stam['sam_checkpoint'] is not None and not isinstance(stam['sam_checkpoint'], str):
        raise ValueError('stam.sam_checkpoint must be a path')
    if type(stam['z_chunk_size']) is not int or stam['z_chunk_size'] < 0:
        raise ValueError('stam.z_chunk_size must be a nonnegative integer')
    if type(stam['activation_checkpointing']) is not bool:
        raise ValueError('stam.activation_checkpointing must be a boolean')
    if type(stam['freeze_during_pida_warmup']) is not bool:
        raise ValueError('stam.freeze_during_pida_warmup must be a boolean')
    if stam['freeze_during_pida_warmup'] and (stam['train_policy']!='joint_after_warmup' or not cfg['pida_da']['enabled'] or cfg['pida_da']['version'] not in (4,5,6,7)):
        raise ValueError('PIDA-only warmup requires PIDA v4/v5/v6/v7 and joint_after_warmup')
    if stam['mode'] != 'off' and stam['train_policy'] != 'frozen':
        ratio = stam['backbone_lr_ratio']
        if type(ratio) not in (int, float) or not math.isfinite(ratio) or ratio <= 0:
            raise ValueError('stam.backbone_lr_ratio must be finite and positive')
    if stam['mode'] != 'off' and stam['train_policy'] == 'joint_after_warmup':
        warmup = stam['warmup_epochs']
        if type(warmup) is not int or not 1 <= warmup < cfg['epochs']['2']:
            raise ValueError('stam.warmup_epochs must be between 1 and Stage II epochs minus 1')
    else:
        stam['warmup_epochs'] = 0
    validate_pida(cfg['pida_da'], stam['mode'], stage)
    protocol = cfg['epoch_protocol']
    fraction = protocol['scan_fraction']
    if type(fraction) not in (int, float) or not 0 < fraction <= 1:
        raise ValueError('epoch_protocol.scan_fraction must be in (0, 1]')
    for key in ('archive_epochs', 'stop_at_convergence', 'use_verified_manifest'):
        if type(protocol[key]) is not bool:
            raise ValueError(f'epoch_protocol.{key} must be a boolean')
    start = cfg['stage2_start_epoch']
    if type(start) is not int or not 1 <= start <= cfg['epochs']['2']:
        raise ValueError('stage2_start_epoch must be inside the Stage II epoch budget')
    if type(cfg['stage2_include_initial']) is not bool:
        raise ValueError('stage2_include_initial must be a boolean')
    if (start != 1 or (cfg['stage2_include_initial'] and not (cfg['pida_da']['enabled'] and cfg['pida_da']['version'] in (2,3,4,5,6,7)))) and stam['mode'] != 'off':
        raise ValueError('Stage II control options require stam.mode=off')
    return cfg


def validate_pida(config, stam_mode, stage):
    if type(config['enabled']) is not bool:
        raise ValueError('pida_da.enabled must be a boolean')
    for key in ('query_chunk_size', 'plane_batch_size'):
        if type(config[key]) is not int or config[key] < 0:
            raise ValueError(f'pida_da.{key} must be a nonnegative integer')
    if config['version'] not in (1,2,3,4,5,6,7) or not math.isfinite(config['temperature']) or config['temperature'] <= 0:
        raise ValueError('Invalid PIDA version or temperature')
    if not math.isfinite(config['lr_ratio']) or config['lr_ratio'] <= 0: raise ValueError('Invalid PIDA LR ratio')
    if config['version'] in (2,3,4,5,6,7) and config['train_policy'] != 'stam':
        raise ValueError('PIDA v2 requires trainable fusion')
    if config['train_policy'] not in ('stam', 'pida_only'):
        raise ValueError('Unknown pida_da.train_policy')
    if config['enabled'] and (stage not in (None, 2) or stam_mode != 'joint'):
        raise ValueError('pida_da.enabled requires Stage II and stam.mode=joint')
    if config['train_policy'] == 'pida_only' and not config['enabled']:
        raise ValueError('pida_da.train_policy=pida_only requires pida_da.enabled')


def load_config(path=None,kind='train'):
    defaults={'train':train_defaults,'simulation':simulation_defaults,'metrics':metric_defaults}[kind]()
    data={} if path is None else yaml.safe_load(Path(path).read_text(encoding='utf-8-sig')) or {}
    cfg=merge_strict(defaults,data)
    if path:
        base=Path(path).resolve().parent
        for key in ['settings_root','settings_csv','cycle_csv','init_weights']:
            if cfg.get(key): cfg[key]=str(resolve(cfg[key],base))
        if kind == 'train' and isinstance(cfg['stam']['sam_checkpoint'], str) and cfg['stam']['sam_checkpoint']:
            cfg['stam']['sam_checkpoint'] = str(resolve(cfg['stam']['sam_checkpoint'], base))
        if 'calibration' in cfg:
            for key in ['csv','root']:
                if cfg['calibration'].get(key): cfg['calibration'][key]=str(resolve(cfg['calibration'][key],base))
    if kind=='train': return validate_train(cfg)
    if kind=='simulation':
        if cfg['calibration']['mode'] not in ('none','post_fdk'): raise ValueError('Calibration must be none or post_fdk')
        if cfg['calibration']['mode']=='post_fdk' and not (cfg['calibration']['csv'] or cfg['calibration']['root']):
            raise ValueError('post_fdk requires calibration csv or root')
        if cfg['view_batch']<1 or cfg['noise']['kind'] not in ('none','poisson'): raise ValueError('Invalid simulation config')
        if cfg['noise']['photons']<=0: raise ValueError('photons must be positive')
        if cfg['prior_mode'] not in ('all_views_fdk','phase_weighted_fdk'): raise ValueError('Invalid prior_mode')
    return cfg
