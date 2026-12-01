import copy
import torch
import pytest

from rstar_marvel.observed_data import SCHEMA
from rstar_marvel.observed_weight_average import average_observed_checkpoints

def checkpoint(x, guided=False):
    p={'schema':SCHEMA,'input_contract':['parent','sparse','static','spacing','targets','coords'],
       'train_ids':['t1','t2'],'val_ids':['v1'],'smoke':False,
       'parent_sha256':'p','calibration_sha256':'c','model_options':{'width':24},
       'motion':True,'refine':True}
    if guided:p['coarse_guidance']={'checkpoint_sha256':'coarse','aniso_checkpoint_sha256':'aniso','fine_scale':.5}
    return {'stage':'joint','epoch':4,'model':{'w':torch.tensor([x,2*x])},'protocol':p,'optimizer':{}}

def test_weights_and_guidance_provenance():
    a,b=checkpoint(1.),checkpoint(5.,True)
    out=average_observed_checkpoints([a,b],['1','2'],[1,3],['t1','t2'],['v1'],'p','c')
    torch.testing.assert_close(out['model']['w'],torch.tensor([4.,8.]))
    assert out['protocol']['coarse_guidance']==b['protocol']['coarse_guidance']
    assert out['protocol']['weight_average']=={'source_sha256':['1','2'],'weights':[.25,.75]}
    assert 'optimizer' not in out and out['stage']=='joint'
    assert a['model']['w'][0]==1 and 'weight_average' not in a['protocol']

@pytest.mark.parametrize('problem',['smoke','train_ids','input_contract','model_options','motion','parent_sha256','stage','weights','conflicting_guide','shape','nonfinite'])
def test_reject_incompatible_or_unverified_weights(problem):
    a,b=checkpoint(1.),checkpoint(2.)
    w=[1,1]
    if problem in ('smoke','train_ids','input_contract','model_options','motion','parent_sha256'):
        b['protocol'][problem]={'smoke':True,'train_ids':['t1'],'input_contract':['PAR'],'model_options':{},'motion':False,'parent_sha256':'wrong'}[problem]
    elif problem=='stage': b['stage']='warmup'
    elif problem=='weights': w=[1,-1]
    elif problem=='conflicting_guide':
        a,b=checkpoint(1.,True),checkpoint(2.,True)
        b['protocol']['coarse_guidance']['aniso_checkpoint_sha256']='wrong'
    elif problem=='shape': b['model']['w']=torch.ones(3)
    elif problem=='nonfinite': b['model']['w'][0]=float('nan')
    with pytest.raises(ValueError):
        average_observed_checkpoints([a,b],['1','2'],w,['t1','t2'],['v1'],'p','c')
