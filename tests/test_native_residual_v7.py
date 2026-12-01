import unittest
import tempfile
from pathlib import Path
import torch
from rstar4d.config import validate_train
from rstar4d.models import create_model,attach_pida,forward_volume
from rstar4d.models.pida_native_residual_v7 import NormalizedNativeResidualUNet,NormalizedDualCommonUNet
from rstar4d.training.trainer import train
from rstar4d.training.checkpoint import atomic_save,load_checkpoint
from rstar4d.models.stam import architecture
from rstar4d.data.contracts import validate_manifest,validate_split,snapshot
from tests.test_training import inputs


class NormalizedResidualTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_feature_scale_and_deep_gradient_after_head_update(self):
        torch.manual_seed(12);x=torch.randn(2,3,3,13,15);target=(.05*x[:,:1]).tanh()
        net=NormalizedNativeResidualUNet(3,(4,8,12));opt=torch.optim.Adam(net.parameters(),lr=1.5e-4);seen={}
        h=net.up1.register_forward_hook(lambda m,i,o:seen.update(rms=float(o.detach().square().mean().sqrt())))
        try:
            self.assertEqual(float(net(x).abs().sum()),0.);self.assertGreater(seen['rms'],.2)
            for _ in range(2):opt.zero_grad();(net(x)-target).square().mean().backward();opt.step()
            stem=net.stem.conv1.weight.grad;self.assertIsNotNone(stem);self.assertGreater(float(stem.square().mean().sqrt()),1e-7)
        finally:h.remove()
        dual=NormalizedDualCommonUNet(3,3,(4,8,12));self.assertEqual(dual(x,x).shape,target.shape)

    def test_exact_host_zero_init_and_native_residual_shapes(self):
        cfg=validate_train({'stam':{'mode':'joint'},'pida_da':{'enabled':True,'version':7,'plane_batch_size':2,'query_chunk_size':16}},2)
        m=create_model(2,stam=cfg['stam']).eval();x=torch.rand(1,2,3,3,13,15);x[:,1]=x[:,1,:1]
        with torch.no_grad():
            base=forward_volume(m,x);attach_pida(m,cfg['pida_da']);m.eval();out,aux=forward_volume(m,x,return_aux=True)
        torch.testing.assert_close(out,base);self.assertEqual(aux['common_residual'].shape,base.shape);self.assertEqual(float(aux['phase_residual'].mean(2).abs().max()),0.)

    def test_real_fixture_warmup_and_resume(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);cfg,manifest,split_path=inputs(root);rows=validate_manifest(manifest);split=validate_split(rows,split_path)
            cfg['stam'].update(mode='joint',train_policy='joint_after_warmup',warmup_epochs=1,freeze_during_pida_warmup=True)
            cfg['pida_da'].update(enabled=True,version=7,plane_batch_size=2,query_chunk_size=16)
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
