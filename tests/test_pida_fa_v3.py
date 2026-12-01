import unittest
import copy
import torch
from rstar4d.config import validate_train
from rstar4d.models import create_model, attach_pida, model_from_checkpoint, forward_volume
from rstar4d.models.pida_da import architecture
from rstar4d.models.pida_fa_v3 import WindowBlock, FeatureAggregation, PyramidPIDAFA
from rstar4d.training.trainer import make_optimizer, make_scheduler, _unfreeze_backbone


class PidaFAV3Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def test_shifted_windows_rectangular_and_small(self):
        for shape in ((2,16,3,5),(2,16,9,13),(1,16,8,8)):
            for shift in (0,4):
                x=torch.randn(*shape,requires_grad=True)
                block=WindowBlock(16,4,8,shift)
                y=block(x)
                self.assertEqual(y.shape,x.shape); self.assertTrue(torch.isfinite(y).all())
                y.square().mean().backward(); self.assertTrue(torch.isfinite(x.grad).all())
                self.assertGreater(float(block.qkv.weight.grad.abs().sum()),0.)

    def test_aggregation_exact_identity_then_learns(self):
        fa=FeatureAggregation(16,8)
        f=torch.randn(2,16,9,13); a=torch.randn(2,8,9,13,requires_grad=True)*.03
        torch.testing.assert_close(fa(f,a),f,rtol=0.,atol=0.)
        optimizer=torch.optim.Adam(fa.parameters(),lr=1e-3)
        for _ in range(2):
            optimizer.zero_grad(); y=fa(f,a.detach()); y.square().mean().backward(); optimizer.step()
        self.assertGreater(float(fa.window1.qkv.weight.grad.abs().sum()),0.)
        self.assertGreater(float((fa(f,a.detach())-f).abs().sum()),0.)

    def test_parent_parity_gradients_and_checkpoint(self):
        cfg=validate_train({'scheduler':'poly','learning_rate':3e-5,'stam':{'mode':'joint','train_policy':'joint_after_warmup','warmup_epochs':1,'lr_ratio':.2,'backbone_lr_ratio':.25},
                 'pida_da':{'enabled':True,'version':3,'lr_ratio':5.,'plane_batch_size':2,'query_chunk_size':17}},2)
        torch.manual_seed(123)
        parent=create_model(2,stam=cfg['stam']).eval(); model=copy.deepcopy(parent); attach_pida(model,cfg['pida_da'])
        self.assertIsInstance(model.pida_da,PyramidPIDAFA)
        x=torch.rand(1,2,2,4,16,16); x[:,1,1]=x[:,1,0]
        with torch.no_grad(): torch.testing.assert_close(forward_volume(model.eval(),x),forward_volume(parent,x),atol=1e-6,rtol=1e-5)
        opt=make_optimizer(model,cfg,True); sch=make_scheduler(opt,cfg,10,2)
        self.assertEqual([g['name'] for g in opt.param_groups],['stam','pida_da'])
        self.assertAlmostEqual(opt.param_groups[0]['lr'],6e-6);self.assertAlmostEqual(opt.param_groups[1]['lr'],1.5e-4)
        for _ in range(3):
            model.train();opt.zero_grad();y=forward_volume(model,x);y.square().mean().backward();opt.step()
        for scale in model.pida_da.scales.values():
            self.assertGreater(float(scale.da.q_encoder[0].weight.grad.abs().sum()),0.)
            self.assertGreater(float(scale.da.kernel.grad.abs().sum()),0.)
            self.assertGreater(float(scale.fa.window1.qkv.weight.grad.abs().sum()),0.)
        self.assertGreater(float(model.pida_da.output_refiner.out.conv1_2.weight.grad.abs().sum()),0.)
        sch.step(); _unfreeze_backbone(model,opt,sch,cfg)
        self.assertAlmostEqual(opt.param_groups[-1]['lr'],7.5e-6*.9**.9,places=12)
        self.assertTrue(all(not p.requires_grad for p in model.stam.sam.parameters()))
        from rstar4d.models.stam import architecture as stam_arch
        saved={'stage':2,'model_profile':'official_v1','config':cfg,'state_dict':model.state_dict(),
               'stam':{'architecture':stam_arch('joint')},'pida_da':architecture(cfg['pida_da'])}
        restored=model_from_checkpoint(saved).eval()
        with torch.no_grad(): torch.testing.assert_close(forward_volume(model.eval(),x),forward_volume(restored,x))

if __name__=='__main__': unittest.main()
