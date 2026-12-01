import tempfile
import unittest
from pathlib import Path
import torch
from rstar4d.training.prior_supervision import oracle_targets,prior_supervision_loss
from rstar4d.config import validate_train
from rstar4d.models import create_model,forward_volume
from rstar4d.training.trainer import train
from rstar4d.training.checkpoint import load_checkpoint,atomic_save
from rstar4d.data.contracts import validate_manifest,validate_split,snapshot
from rstar4d.models.stam import architecture
from rstar4d.utils.io import read_jsonl
from tests.test_training import inputs

class PriorSupervisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_oracle_local_gate_and_mask(self):
        base=torch.zeros(1,1,2,2,4,4,requires_grad=True);prior=torch.ones_like(base);target=torch.zeros_like(base);target[...,2:]=1.
        valid=torch.ones_like(base,dtype=torch.bool);valid[:,:,:,1]=False
        out=oracle_targets(base,prior,target,valid,block=(1,2,2),shift=0)
        torch.testing.assert_close(out['alpha'][:,:,:,:1],target[:,:,:,:1]);self.assertFalse(out['alpha'].requires_grad)
        self.assertEqual(float(out['flow'].abs().sum()),0.)
        self.assertEqual(float(out['gain'][:,:,:,1].abs().sum()),0.)

    def test_known_local_translation(self):
        torch.manual_seed(4);p=torch.rand(1,1,2,2,6,6);base=torch.zeros_like(p)
        # Sampling target(x) from prior(x + 1 along Y), with border replication.
        target=torch.cat((p[...,1:,:],p[...,-1:,:]),dim=-2)
        r=oracle_targets(base,p,target,torch.ones_like(p,dtype=torch.bool),block=(2,6,6),shift=1)
        torch.testing.assert_close(r['alpha'],torch.ones_like(r['alpha']),rtol=1e-5,atol=1e-6)
        torch.testing.assert_close(r['flow'][:,1],torch.ones_like(r['flow'][:,1]));self.assertEqual(float(r['flow'][:,2].abs().sum()),0.)

    def test_auxiliary_loss_gradients_and_train_only(self):
        base=torch.zeros(1,1,2,2,4,4,requires_grad=True);prior=torch.ones_like(base);target=torch.ones_like(base);mask=torch.ones_like(base,dtype=torch.bool)
        gate=torch.zeros_like(base,requires_grad=True);flow=torch.ones(1,3,2,2,4,4,requires_grad=True);warp=torch.zeros_like(base,requires_grad=True)
        aux={'base':base,'gate':gate,'flow':flow,'warp':warp};cfg={'prior_gate_weight':.2,'prior_flow_weight':.08,'prior_warp_weight':.05,'prior_block':[1,2,2],'prior_shift':1}
        loss=prior_supervision_loss(aux,prior,target,mask,cfg);loss['total'].backward()
        self.assertGreater(float(gate.grad.abs().sum()),0.);self.assertGreater(float(flow.grad.abs().sum()),0.);self.assertGreater(float(warp.grad.abs().sum()),0.)
        self.assertIsNone(base.grad)
        self.assertAlmostEqual(float(loss['oracle_alpha_mean']),1.)

    def test_auxiliary_forward_equality_and_shape(self):
        c=validate_train({'stam':{'mode':'joint'},'pida_da':{'enabled':True,'version':4}},2);m=create_model(2,stam=c['stam'],pida_da=c['pida_da']).eval()
        x=torch.rand(1,2,2,3,9,11);x[:,1,1]=x[:,1,0]
        with torch.no_grad():y,aux=forward_volume(m,x,return_aux=True);torch.testing.assert_close(y,forward_volume(m,x))
        self.assertEqual(aux['flow'].shape,(1,3,2,3,9,11));self.assertEqual(aux['gate'].shape,y.shape)

    def test_real_trainer_auxiliary_loss_and_resume_fixture(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);cfg,manifest,split_path=inputs(root);rows=validate_manifest(manifest);split=validate_split(rows,split_path)
            cfg['stam'].update(mode='joint',train_policy='joint_after_warmup',warmup_epochs=1)
            cfg['pida_da'].update(enabled=True,version=4,plane_batch_size=2,query_chunk_size=16)
            cfg['loss'].update(prior_gate_weight=.2,prior_flow_weight=.08,prior_warp_weight=.05,prior_block=[2,8,8],prior_shift=1)
            cfg['steps_per_epoch']['2']=1;cfg['scheduler']='poly';cfg['stage2_include_initial']=True
            parent=create_model(2,stam=cfg['stam']);p=root/'parent.pt'
            atomic_save(p,{'schema_version':1,'checkpoint_kind':'weights','stage':2,'model_profile':'official_v1','state_dict':parent.state_dict(),
                'stam':{'architecture':architecture('joint'),'sam_source':{'sha256':'fixture'}},'normalization':cfg['normalization'],
                'intensity_domain':'mu','calibration_application':'none','split':split,'data_snapshot':snapshot(rows,split)})
            run=root/'run';train(cfg,manifest,split,run,2,init={'path':p,'source_stage':2,'kind':'stam'},stop_after_epoch=1)
            first=load_checkpoint(run/'checkpoints/last.pt');train(cfg,manifest,split,run,2,resume=run/'checkpoints/last.pt')
            last=load_checkpoint(run/'checkpoints/last.pt');self.assertEqual(last['completed_epoch'],2);self.assertGreater(last['step'],first['step'])
            events=[e for e in read_jsonl(run/'train.jsonl') if e['event']=='epoch'];self.assertTrue(all(e['train_prior_gate_loss']>=0 and e['train_prior_supervision_total']>0 for e in events))

if __name__=='__main__':unittest.main()
