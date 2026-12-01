import unittest
import copy
import torch
from rstar4d.models import create_model, attach_pida, model_from_checkpoint, forward_volume
from rstar4d.models.pida_da import architecture, is_pida_parameter
from rstar4d.training.trainer import make_optimizer
from rstar4d.training.losses import compute_loss
from rstar4d.config import validate_train
from rstar4d.models.pida_v2 import calibrated_match, PyramidPIDA


class PidaV2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_match_calibrated_local_and_global(self):
        torch.manual_seed(8)
        q = torch.randn(2, 16, 7, 9, requires_grad=True)
        k = q.detach().clone().requires_grad_(True)
        center = torch.arange(63).expand(2, -1)
        for radius in (0, 2):
            ix, weight = calibrated_match(q, k, radius=radius, temperature=12., sigma=2., query_chunk_size=17)
            torch.testing.assert_close(ix, center)
            self.assertGreater(float(weight.median()), .5)
            self.assertTrue(torch.isfinite(weight).all())
            weight.mean().backward(retain_graph=True)
        self.assertGreater(float(q.grad.abs().sum()), 0)
        self.assertGreater(float(k.grad.abs().sum()), 0)

    def test_local_boundary_and_no_far_match(self):
        # A reference key outside the search window is never returned.
        q = torch.zeros(1, 2, 4, 5); q[:,0] = 1
        k = torch.zeros_like(q); k[:,1] = 1; k[:,0,-1,-1] = 1
        ix, strength = calibrated_match(q, k, radius=1, temperature=12., sigma=2., query_chunk_size=0)
        self.assertNotEqual(int(ix[0,0]), 19)
        self.assertTrue(torch.isfinite(strength).all())
        self.assertTrue(((ix//5 - torch.arange(20)[None]//5).abs() <= 1).all())
        self.assertTrue(((ix%5 - torch.arange(20)[None]%5).abs() <= 1).all())

    def test_identity_joint_training_and_checkpoint(self):
        torch.manual_seed(7)
        config = validate_train({'stam': {'mode':'joint','train_policy':'joint'},
            'pida_da': {'enabled':True,'version':2,'plane_batch_size':2,'query_chunk_size':16}}, 2)
        parent = create_model(2, stam=config['stam']).eval()
        model = copy.deepcopy(parent)
        attach_pida(model, config['pida_da'])
        self.assertIsInstance(model.pida_da, PyramidPIDA)
        x = torch.rand(1,2,2,4,16,16); x[:,1,1]=x[:,1,0]
        with torch.no_grad():
            y0 = forward_volume(parent,x)
            y1 = forward_volume(model,x)
        torch.testing.assert_close(y0, y1, atol=2e-6, rtol=2e-5)
        for name in ('conv5_2','conv6_2','conv7_2'):
            self.assertTrue(is_pida_parameter(name+'.conv1.pida_weight'))
        optimizer = make_optimizer(model, config, False)
        self.assertEqual([g['name'] for g in optimizer.param_groups], ['stam','pida_da','backbone'])
        self.assertTrue(all(not p.requires_grad for p in model.stam.sam.parameters()))
        model.train()
        for _ in range(2):
            optimizer.zero_grad()
            pred = forward_volume(model, x)
            pred.square().mean().backward()
            optimizer.step()
        for scale in model.pida_da.scales.values():
            self.assertTrue(any(p.grad is not None and float(p.grad.abs().sum())>0 for p in scale.q_encoder.parameters()))
            self.assertTrue(any(p.grad is not None and float(p.grad.abs().sum())>0 for p in scale.k_encoder.parameters()))
            self.assertGreater(float(scale.kernel.grad.abs().sum()),0)
        from rstar4d.models.stam import architecture as stam_arch
        saved={'stage':2,'model_profile':'official_v1','config':config,'state_dict':model.state_dict(),
               'stam':{'architecture':stam_arch('joint')},'pida_da':architecture(config['pida_da'])}
        restored=model_from_checkpoint(saved).eval()
        with torch.no_grad():
            torch.testing.assert_close(forward_volume(model.eval(),x),forward_volume(restored,x))

    def test_psnr_selection_uses_equal_scan_not_mean_voxel_error(self):
        from rstar4d.training.trainer import reconstruction_statistics, checkpoint_selection_score
        metrics = reconstruction_statistics({'one': {'sse':4.,'count':4}, 'two': {'sse':36.,'count':1}}, .05, .02)
        self.assertAlmostEqual(metrics['cases_psnr']['one'], 10*__import__('math').log10(6.25))
        self.assertAlmostEqual(metrics['cases_psnr']['two'], 10*__import__('math').log10(6.25/36.))
        self.assertAlmostEqual(metrics['psnr_db'], sum(metrics['cases_psnr'].values())/2)
        history=[{'validation_cases':{'one':.2,'two':.4},'validation_cases_psnr':{'one':32.,'two':28.}}]
        self.assertAlmostEqual(checkpoint_selection_score(history,['one','two'],'psnr'),-30.)
        self.assertAlmostEqual(checkpoint_selection_score(history,['one','two'],'l1'),.3)

    def test_mse_loss_preserves_default(self):
        pred=torch.tensor([[[[[[1.,2.]]]]]],requires_grad=True)
        target=torch.zeros_like(pred); mask=torch.tensor([[[[[[True,False]]]]]])
        result=compute_loss(pred,target,mask,2,{'kind':'l1','ssim_weight':0.,'l1_weight':.5,'mse_weight':3.})
        self.assertAlmostEqual(float(result['total']),3.5)
        result['total'].backward(); self.assertAlmostEqual(float(pred.grad.flatten()[0]),6.5)
        self.assertEqual(float(pred.grad.flatten()[1]),0.)
        legacy=compute_loss(pred.detach(),target,mask,2,{'kind':'l1'})
        self.assertEqual(float(legacy['total']),1.)

if __name__=='__main__': unittest.main()
