"""Create validation-only weight compositions of a learned host and PIDA v4.

The original checkpoints are read-only. Host extraction exactly removes v2's
optional concat weights and DA branch; the v4 PIDA weights remain unchanged.
No performance gain is assumed until measured on an untouched validation set.
"""
import argparse
import copy
from pathlib import Path
from rstar4d.config import train_defaults
from rstar4d.models import model_from_checkpoint
from rstar4d.training.checkpoint import load_checkpoint,atomic_save
from rstar4d.utils.io import sha256,atomic_json

FIELDS=('schema_version','stage','model_profile','completed_epoch','step','config','stam','pida_da','normalization',
        'intensity_domain','calibration_application','temporal_topologies','data_snapshot','split','manifest',
        'validation_samples','parent_checkpoint_sha256','initialization','prior_modes')


def _weights(source,state):
    payload={name:copy.deepcopy(source[name]) for name in FIELDS if name in source}
    payload.update(checkpoint_kind='weights',state_dict=state)
    return payload


def extract_host(v2):
    if v2.get('stage')!=2 or v2.get('pida_da',{}).get('version')!=2 or not v2.get('stam'):
        raise ValueError('Expected a v2 STAM Stage-II checkpoint')
    state={k:v for k,v in v2['state_dict'].items() if not k.startswith('pida_da.') and not k.endswith('.pida_weight')}
    host=_weights(v2,state);host['pida_da']={'enabled':False};host['config']['pida_da']=train_defaults()['pida_da']
    # Strict reconstruction of the unmodified host verifies all state keys.
    model_from_checkpoint(host)
    host['composition']={'kind':'v2_host_extracted','host_epoch':v2['completed_epoch']}
    return host


def compose_payload(v2,v4):
    if v4.get('stage')!=2 or v4.get('pida_da',{}).get('version')!=4 or not v4.get('stam'):
        raise ValueError('Expected a v4 PIDA checkpoint')
    for key in ('data_snapshot','split','model_profile','normalization','intensity_domain','calibration_application','parent_checkpoint_sha256'):
        if v2.get(key)!=v4.get(key):raise ValueError(f'Composition source mismatch: {key}')
    if v2['stam']['architecture']!=v4['stam']['architecture']:raise ValueError('STAM architecture mismatch')
    host=extract_host(v2)['state_dict'];base_keys={k for k in v4['state_dict'] if not k.startswith('pida_da.')}
    if base_keys!=set(host):raise ValueError('Host parameter keys differ')
    for k in base_keys:
        if host[k].shape!=v4['state_dict'][k].shape or host[k].dtype!=v4['state_dict'][k].dtype:
            raise ValueError(f'Host parameter mismatch: {k}')
    state={k:v if k.startswith('pida_da.') else host[k] for k,v in v4['state_dict'].items()}
    result=_weights(v4,state);result['composition']={'kind':'v2_host_plus_v4_head','host_epoch':v2['completed_epoch'],'pida_epoch':v4['completed_epoch']}
    result['completed_epoch']=0;result['step']=0
    model_from_checkpoint(result)
    return result


def compose(v2_path,v4_path,out):
    out.mkdir(parents=True,exist_ok=True);host_path=out/'v2_host.pt';merged_path=out/'v2_host_v4.pt'
    if host_path.exists() or merged_path.exists():raise FileExistsError('Composition output already exists; use a new directory')
    v2=load_checkpoint(v2_path,False);v4=load_checkpoint(v4_path,False)
    host=extract_host(v2);merged=compose_payload(v2,v4)
    sources={'v2_path':str(v2_path.resolve()),'v2_sha256':sha256(v2_path),'v4_path':str(v4_path.resolve()),'v4_sha256':sha256(v4_path)}
    host['composition'].update(sources);merged['composition'].update(sources)
    atomic_save(host_path,host);atomic_save(merged_path,merged)
    atomic_json(out/'provenance.json',{**sources,'host_sha256':sha256(host_path),'merged_sha256':sha256(merged_path),'host_epoch':v2['completed_epoch'],'pida_epoch':v4['completed_epoch']})

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--v2',type=Path,required=True);p.add_argument('--v4',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();compose(a.v2,a.v4,a.out)
