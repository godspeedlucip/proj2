import tempfile
import unittest
from pathlib import Path
import torch
from rstar4d.config import validate_train
from rstar4d.models import create_model,attach_pida,forward_volume
from rstar4d.models.pida_native_residual_v6 import NativeResidualUNet,DualNativeCommonUNet
from rstar4d.training.native_residual_supervision import residual_supervision
from rstar4d.training.trainer import train
from rstar4d.training.checkpoint import atomic_save,load_checkpoint
from rstar4d.models.stam import architecture
from rstar4d.data.contracts import validate_manifest,validate_split,snapshot
from tests.test_training import inputs


class NativeResidualTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_native_z_preserved_and_initial_zero(self):
        x=torch.randn(2,3,3,13,15);u=NativeResidualUNet(3,(4,8,12));seen=[]
        handles=[layer.register_forward_hook(lambda m,i,o:seen.append(o.shape[-3])) for layer in u.downs]
        try:y=u(x)
        finally:
            for h in handles:h.remove()
        self.assertEqual(y.shape,(2,1,3,13,15));self.assertEqual(seen,[3,3]);self.assertEqual(float(y.abs().sum()),0.)
        dual=DualNativeCommonUNet(3,3,(4,8,12));self.assertEqual(dual(x,x).shape,y.shape)

    def test_residual_supervision_targets_and_detach(self):
        pre=torch.zeros(1,1,3,2,3,4,requires_grad=True);target=torch.ones_like(pre)*.4;target[:,:,0]+=.1;target[:,:,2]-=.1
        common=torch.ones_like(pre)*.4;phase=target-common;valid=torch.ones_like(pre,dtype=torch.bool)
        a=residual_supervision({'pre_residual':pre,'common_residual':common,'phase_residual':phase},target,valid)
        self.assertAlmostEqual(float(a['common_loss']),0.,places=6);self.assertAlmostEqual(float(a['phase_loss']),0.,places=6)
        common=torch.zeros_like(pre,requires_grad=True);phase=torch.zeros_like(pre,requires_grad=True)
        a=residual_supervision({'pre_residual':pre,'common_residual':common,'phase_residual':phase},target,valid)
        (a['common_loss']+a['phase_loss']).backward();self.assertIsNone(pre.grad);self.assertGreater(float(common.grad.abs().sum()),0.)
        self.assertGreater(float(phase.grad.abs().sum()),0.)

    def test_exact_parent_and_common_phase_shape(self):
        cfg=validate_train({'stam':{'mode':'joint'},'pida_da':{'enabled':True,'version':6,'plane_batch_size':2,'query_chunk_size':16}},2)
        m=create_model(2,stam=cfg['stam']).eval();x=torch.rand(1,2,3,3,13,15);x[:,1]=x[:,1,:1]
        with torch.no_grad():
            base=forward_volume(m,x);attach_pida(m,cfg['pida_da']);m.eval();out,aux=forward_volume(m,x,return_aux=True)
            torch.testing.assert_close(out,base);torch.testing.assert_close(out,forward_volume(m,x));self.assertEqual(aux['common_residual'].shape,out.shape)
            torch.testing.assert_close(aux['common_residual'],aux['common_residual'][:,:,:1].expand_as(out));self.assertEqual(float(aux['phase_residual'].mean(2).abs().max()),0.)

    def test_real_trainer_pida_only_then_resume(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);cfg,manifest,split_path=inputs(root);rows=validate_manifest(manifest);split=validate_split(rows,split_path)
            cfg['stam'].update(mode='joint',train_policy='joint_after_warmup',warmup_epochs=1,freeze_during_pida_warmup=True)
            cfg['pida_da'].update(enabled=True,version=6,plane_batch_size=2,query_chunk_size=16)
            cfg['loss'].update(prior_gate_weight=.1,prior_flow_weight=.05,prior_warp_weight=.05,prior_common_weight=2.,prior_phase_weight=1.,prior_block=[2,8,8],prior_shift=1,prior_z_shift=1,prior_gate_target='current_warp')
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

if __name__=='__main__':unittest.main()
