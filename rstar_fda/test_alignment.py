"""Tests for gradient direction, frozen paths, real host compatibility and saved runs."""
import json
import os
from pathlib import Path
import sys
import unittest
import torch
from torch import nn

from study import HERE, SOURCE, PUBLIC, TEST_Z, get_network, starts_for_train
from alignment import (Critic, prior_features, alignment_loss, critic_step, gradient_penalty,
                       prior_only_optimizer)

sys.path.insert(0, str(SOURCE))
from rstar4d.models.model import forward_volume, create_model, model_from_checkpoint
from rstar4d.training.checkpoint import load_checkpoint


class MeanFirst(nn.Module):
    def forward(self, x):
        return x[:, 0, 0, 0]*2


class TestAlignment(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        torch.set_num_threads(2)

    def test_sign_and_gp(self):
        a = torch.ones(4,1,2,2, requires_grad=True)
        b = torch.zeros_like(a, requires_grad=True)
        self.assertAlmostEqual(gradient_penalty(MeanFirst(),a,b).item(),1.)
        loss = alignment_loss(MeanFirst(),a,b)
        loss.backward()
        self.assertAlmostEqual(loss.item(),2.)
        self.assertEqual(a.grad.sum().item(),2.)
        self.assertEqual(b.grad.sum().item(),-2.)

    def test_critic_update_cannot_change_encoder(self):
        net,_,_ = get_network(SOURCE,PUBLIC,True,"cpu")
        d = Critic(size=24)
        opt = torch.optim.Adam(d.parameters())
        saved = next(d.parameters()).detach().clone()
        a,b = [prior_features(net, torch.rand(2,4,24,24)) for _ in range(2)]
        self.assertEqual(a.shape,(4,16,24,24))
        critic_step(d,opt,a,b)
        self.assertFalse(torch.equal(saved, next(d.parameters())))
        self.assertTrue(all(p.grad is None for p in net.parameters()))
        alignment_loss(d,a,b).backward()
        self.assertTrue(all(p.grad is None for p in d.parameters()))
        self.assertGreater(net.conv1.conv1.weight.grad[:,1].abs().sum().item(),0.)

    def test_original_output_and_input_mask(self):
        net,_,_ = get_network(SOURCE,PUBLIC,True,"cpu")
        for t in [10,11]:
            x = torch.randn(1,2,t,4,24,24)
            before = forward_volume(net,x).detach()
            opt,hook = prior_only_optimizer(net,1e-4)
            initial = net.conv1.conv1.weight.detach().clone()
            f = prior_features(net,x[:,1,0])
            self.assertEqual(f.shape,(2,16,24,24))
            after = forward_volume(net,x)
            self.assertTrue(torch.equal(before,after))
            after.square().mean().backward()
            opt.step()
            self.assertTrue(torch.equal(net.conv1.conv1.weight[:,0],initial[:,0]))
            self.assertFalse(torch.equal(net.conv1.conv1.weight[:,1],initial[:,1]))
            hook.remove()

    def test_joint_stam_pida_v1_interface(self):
        m = create_model(2,"pig_ordered_v1",stam={"mode":"joint"},
                         pida_da={"enabled":True, "version":1,"train_policy":"stam"})
        opt,hook = prior_only_optimizer(m,1e-4)
        x = torch.rand(1,2,10,2,16,16)
        y = forward_volume(m,x)
        self.assertEqual(y.shape,(1,1,10,2,16,16))
        d = Critic(size=16)
        s,r = [prior_features(m,torch.rand(1,2,16,16)) for _ in range(2)]
        (y.square().mean()+.01*alignment_loss(d,s,r)).backward()
        self.assertTrue(torch.isfinite(m.conv1.conv1.weight.grad).all())
        self.assertGreater(m.conv1.conv1.weight.grad[:,1].abs().sum().item(),0.)
        self.assertFalse(m.conv1.conv1.weight.grad[:,0].any().item())
        self.assertTrue(all(p.grad is None for p in m.stam.parameters()))
        self.assertTrue(all(p.grad is None for p in m.pida_da.parameters()))
        opt.step()
        hook.remove()

    def test_paired_runs(self):
        results = Path(os.environ.get("RSTAR_FDA_RESULTS", HERE / "results"))
        if "RSTAR_FDA_RESULTS" not in os.environ and not (results / "pilot").exists():
            self.skipTest("Optional three-seed training outputs not present")
        original = torch.load(PUBLIC,map_location="cpu",weights_only=True)
        for tag in ["pilot","seed2027","seed2028"]:
            folder = results/tag
            def log(stem):
                return json.loads((folder/(stem+".json")).read_text(encoding="utf-8"))
            a,b = log("supervised"),log("aligned")
            self.assertEqual(len(a),200)
            self.assertEqual([r["zyx"] for r in a],[r["zyx"] for r in b])
            self.assertTrue(all(r["zyx"][0] in starts_for_train(256,8) for r in b))
            self.assertTrue(all(r["grad_align_weighted"]>0 for r in b if "grad_align_weighted" in r))
            for stem in ["aligned","supervised"]:
                state = load_checkpoint(folder/(stem+".pt"),require_training=False)
                m = model_from_checkpoint(state)
                changed = [k for k,v in m.state_dict().items() if not torch.equal(v,original[k])]
                self.assertEqual(changed,["conv1.conv1.weight"])
                self.assertTrue(torch.equal(original[changed[0]][:,0], m.conv1.conv1.weight[:,0]))
            self.assertFalse(set(TEST_Z).intersection(starts_for_train(256,8)))


if __name__=="__main__":
    unittest.main(verbosity=2)
