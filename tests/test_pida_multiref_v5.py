import unittest
import tempfile
from pathlib import Path
import torch
from rstar4d.config import validate_train
from rstar4d.models import create_model,attach_pida,forward_volume
from rstar4d.models.pida_multiref_v5 import neighbor_states,lowpass_volume,bounded_gates,NativeReferenceMatcher
from rstar4d.training.multi_prior_supervision import multi_oracle_targets,multi_prior_supervision_loss
from rstar4d.training.trainer import train
from rstar4d.training.checkpoint import atomic_save,load_checkpoint
from rstar4d.models.stam import architecture
from rstar4d.data.contracts import validate_manifest,validate_split,snapshot
from tests.test_training import inputs


class MultiRefTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_neighbor_edges_and_frequency_conservation(self):
        x=torch.arange(3.).reshape(1,1,3,1,1,1).expand(1,1,3,2,4,4)
        prev,nxt=neighbor_states(x)
        torch.testing.assert_close(prev[0,0,:,0,0,0],torch.tensor([0.,0.,1.]))
        torch.testing.assert_close(nxt[0,0,:,0,0,0],torch.tensor([1.,2.,2.]))
        torch.testing.assert_close(lowpass_volume(x),x)

    def test_gates_zero_gradient_and_bounds(self):
        h=torch.zeros(1,4,2,1,2,2,requires_grad=True);a=bounded_gates(h)
        self.assertEqual(float(a.abs().sum()),0.);a.sum().backward();self.assertGreater(float(h.grad.abs().sum()),0.)
        negative=torch.full_like(h,-.2,requires_grad=True);bounded_gates(negative).sum().backward();self.assertGreater(float(negative.grad.abs().sum()),0.)
        a=bounded_gates(torch.randn(1,4,2,1,2,2)*10)
        self.assertGreaterEqual(float(a.min()),0.);self.assertLessEqual(float((a[:,:2].max(1).values+a[:,2:].sum(1)).max()),1.000001)

    def test_native_matcher_constant_shape_gradient(self):
        m=NativeReferenceMatcher(channels=4);x=torch.ones(1,1,2,3,9,11,requires_grad=True)
        flow,confidence=m(x,x)
        self.assertEqual(flow.shape,(1,3,2,3,9,11));self.assertEqual(confidence.shape,x.shape)
        self.assertTrue(torch.isfinite(flow).all());self.assertTrue((confidence>0).all())
        (flow.square().mean()+confidence.mean()).backward();self.assertTrue(any(p.grad is not None for p in m.parameters()))

    def test_parent_exact_zero_and_auxiliary_shapes(self):
        cfg=validate_train({'stam':{'mode':'joint'},'pida_da':{'enabled':True,'version':5,'plane_batch_size':2,'query_chunk_size':16}},2)
        m=create_model(2,stam=cfg['stam']).eval();x=torch.rand(1,2,3,3,13,15);x[:,1]=x[:,1,:1]
        with torch.no_grad():base=forward_volume(m,x);attach_pida(m,cfg['pida_da']);m.eval();out,aux=forward_volume(m,x,return_aux=True)
        torch.testing.assert_close(out,base);torch.testing.assert_close(out,forward_volume(m,x));self.assertEqual(aux['gates'].shape,(1,4,3,3,13,15))
        self.assertEqual(aux['flows'].shape,(1,9,3,3,13,15));self.assertEqual(aux['warps'].shape,(1,3,3,3,13,15))

    def test_current_reference_supervision_selects_useful_temporal(self):
        base=torch.zeros(1,1,2,2,4,4);gt=torch.ones_like(base);valid=torch.ones_like(base,dtype=torch.bool)
        prior=-torch.ones_like(base);warps=torch.cat((prior,gt,prior),1)
        labels=multi_oracle_targets(base,warps,gt,valid,block=(2,4,4),xy=0,zshift=0)
        self.assertEqual(float(labels['gates'][:,2].min()),1.);self.assertEqual(float(labels['gates'][:,:2].abs().sum()),0.)
        aux={'base':base.requires_grad_(),'gates':torch.zeros(1,4,2,2,4,4,requires_grad=True),
             'flows':torch.zeros(1,9,2,2,4,4,requires_grad=True),'warps':warps.requires_grad_()}
        cfg={'prior_gate_weight':.2,'prior_flow_weight':.2,'prior_warp_weight':.1,'prior_block':[2,4,4],'prior_shift':0,'prior_z_shift':0}
        value=multi_prior_supervision_loss(aux,prior,gt,valid,cfg)
        self.assertGreater(float(value['gate_loss']),0.);value['total'].backward();self.assertGreater(float(aux['gates'].grad.abs().sum()),0.);self.assertIsNone(base.grad)

    def test_real_trainer_pida_only_then_resume(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);cfg,manifest,split_path=inputs(root);rows=validate_manifest(manifest);split=validate_split(rows,split_path)
            cfg['stam'].update(mode='joint',train_policy='joint_after_warmup',warmup_epochs=1,freeze_during_pida_warmup=True)
            cfg['pida_da'].update(enabled=True,version=5,plane_batch_size=2,query_chunk_size=16)
            cfg['loss'].update(prior_gate_weight=.2,prior_flow_weight=.2,prior_warp_weight=.1,prior_block=[2,8,8],prior_shift=1,prior_z_shift=1,prior_gate_target='current_warp')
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

if __name__=='__main__':unittest.main()
