import tempfile
import unittest
from pathlib import Path
import torch
from rstar4d.config import validate_train
from rstar4d.models import create_model,forward_volume
from rstar4d.models.stam import architecture
from rstar4d.training.prior_supervision import prior_supervision_loss
from rstar4d.training.trainer import make_optimizer,make_scheduler,_unfreeze_backbone,train
from rstar4d.data.contracts import validate_manifest,validate_split,snapshot
from rstar4d.training.checkpoint import atomic_save,load_checkpoint
from tests.test_training import inputs

class CalibratedPriorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_gate_target_uses_actual_warp_not_ideal(self):
        base=torch.zeros(1,1,2,2,4,4);prior=torch.ones_like(base);target=torch.ones_like(base);valid=torch.ones_like(base,dtype=torch.bool)
        aux={'base':base,'gate':torch.zeros_like(base,requires_grad=True),'flow':torch.zeros(1,3,2,2,4,4,requires_grad=True),'warp':-torch.ones_like(base,requires_grad=True)}
        cfg={'prior_gate_weight':.2,'prior_flow_weight':.2,'prior_warp_weight':.1,'prior_block':[1,2,2],'prior_shift':1,'prior_gate_target':'current_warp'}
        x=prior_supervision_loss(aux,prior,target,valid,cfg)
        self.assertAlmostEqual(float(x['oracle_alpha_mean']),0.);self.assertAlmostEqual(float(x['oracle_ideal_alpha_mean']),1.)
        self.assertAlmostEqual(float(x['gate_loss']),0.);self.assertGreater(float(x['warp_loss']),0.)
        cfg['prior_gate_target']='ideal_shift';y=prior_supervision_loss(aux,prior,target,valid,cfg);self.assertAlmostEqual(float(y['gate_loss']),1.)

    def test_pida_only_warmup_and_poly_unfreeze(self):
        cfg=validate_train({'scheduler':'poly','learning_rate':3e-5,'epochs':{'2':10},'stam':{'mode':'joint','train_policy':'joint_after_warmup','warmup_epochs':2,'lr_ratio':.2,'backbone_lr_ratio':.25,'freeze_during_pida_warmup':True},'pida_da':{'enabled':True,'version':4,'lr_ratio':5.}},2)
        m=create_model(2,stam=cfg['stam'],pida_da=cfg['pida_da']);opt=make_optimizer(m,cfg,True);scheduler=make_scheduler(opt,cfg,10,2)
        self.assertEqual([g['name'] for g in opt.param_groups],['pida_da']);self.assertTrue(all(not p.requires_grad for n,p in m.named_parameters() if not n.startswith('pida_da.')))
        for _ in range(2):opt.step();scheduler.step()
        _unfreeze_backbone(m,opt,scheduler,cfg)
        self.assertEqual([g['name'] for g in opt.param_groups],['pida_da','stam','backbone'])
        self.assertAlmostEqual(opt.param_groups[1]['lr'],6e-6*.8**.9,places=12);self.assertAlmostEqual(opt.param_groups[2]['lr'],7.5e-6*.8**.9,places=12)
        self.assertTrue(all(not p.requires_grad for p in m.stam.sam.parameters()))
        self.assertEqual([g['name'] for g in make_optimizer(m,cfg,False).param_groups],['pida_da','stam','backbone'])

    def test_real_pida_only_stage_then_resume_unfreeze(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);cfg,manifest,split_path=inputs(root);rows=validate_manifest(manifest);split=validate_split(rows,split_path)
            cfg['stam'].update(mode='joint',train_policy='joint_after_warmup',warmup_epochs=1,freeze_during_pida_warmup=True)
            cfg['pida_da'].update(enabled=True,version=4,plane_batch_size=2,query_chunk_size=16)
            cfg['loss'].update(prior_gate_weight=.2,prior_flow_weight=.2,prior_warp_weight=.1,prior_block=[2,8,8],prior_shift=1,prior_gate_target='current_warp')
            cfg['steps_per_epoch']['2']=1;cfg['scheduler']='poly';cfg['stage2_include_initial']=True
            parent=create_model(2,stam=cfg['stam']);p=root/'parent.pt';state=parent.state_dict()
            atomic_save(p,{'schema_version':1,'checkpoint_kind':'weights','stage':2,'model_profile':'official_v1','state_dict':state,
                'stam':{'architecture':architecture('joint'),'sam_source':{'sha256':'fixture'}},'normalization':cfg['normalization'],
                'intensity_domain':'mu','calibration_application':'none','split':split,'data_snapshot':snapshot(rows,split)})
            run=root/'run';train(cfg,manifest,split,run,2,init={'path':p,'source_stage':2,'kind':'stam'},stop_after_epoch=1)
            first=load_checkpoint(run/'checkpoints/last.pt');self.assertEqual(first['stam']['param_groups'],['pida_da'])
            self.assertTrue(all(torch.equal(state[k],first['state_dict'][k]) for k in state))
            train(cfg,manifest,split,run,2,resume=run/'checkpoints/last.pt');last=load_checkpoint(run/'checkpoints/last.pt')
            self.assertEqual(last['stam']['param_groups'],['pida_da','stam','backbone']);self.assertEqual(last['completed_epoch'],2)
            self.assertTrue(all(torch.equal(state[k],last['state_dict'][k]) for k in state if k.startswith('stam.sam.')))
            self.assertTrue(any(not torch.equal(state[k],last['state_dict'][k]) for k in state if not k.startswith('stam.sam.')))

if __name__=='__main__':unittest.main()
