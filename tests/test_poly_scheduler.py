import unittest
import torch
from rstar4d.config import validate_train
from rstar4d.models import create_model
from rstar4d.training.trainer import make_scheduler, make_optimizer, _unfreeze_backbone


class PolynomialScheduleTests(unittest.TestCase):
    def test_nnunet_curve_per_parameter_group_and_resume(self):
        config=validate_train({'scheduler':'poly','poly_power':.9},2)
        p,q=torch.nn.Parameter(torch.ones(1)),torch.nn.Parameter(torch.ones(1))
        opt=torch.optim.Adam([{'params':[p],'lr':3e-5},{'params':[q],'lr':7.5e-6}])
        sch=make_scheduler(opt,config,10,2)
        for epoch in range(6):
            for group,base in zip(opt.param_groups,(3e-5,7.5e-6)):
                self.assertAlmostEqual(group['lr'],base*(1-epoch/10)**.9,places=12)
            if epoch<5: opt.step(); sch.step()
        opt2=torch.optim.Adam([{'params':[p],'lr':3e-5},{'params':[q],'lr':7.5e-6}]); sch2=make_scheduler(opt2,config,10,2)
        opt2.load_state_dict(opt.state_dict()); sch2.load_state_dict(sch.state_dict())
        for epoch in range(6,11):
            opt2.step(); sch2.step()
            for group,base in zip(opt2.param_groups,(3e-5,7.5e-6)):
                self.assertAlmostEqual(group['lr'],base*(1-epoch/10)**.9,places=12)

    def test_unfreeze_adds_group_at_same_poly_epoch(self):
        torch.set_num_threads(1)
        config=validate_train({'scheduler':'poly','poly_power':.9,'learning_rate':3e-5,
            'epochs':{'2':10},'stam':{'mode':'joint','train_policy':'joint_after_warmup','warmup_epochs':2,'backbone_lr_ratio':.25},
            'pida_da':{'enabled':True,'version':2}},2)
        model=create_model(2,stam=config['stam'],pida_da=config['pida_da'])
        opt=make_optimizer(model,config,True); sch=make_scheduler(opt,config,10,2)
        for _ in range(2): opt.step(); sch.step()
        _unfreeze_backbone(model,opt,sch,config)
        self.assertEqual([g['name'] for g in opt.param_groups],['stam','pida_da','backbone'])
        self.assertAlmostEqual(opt.param_groups[-1]['lr'],7.5e-6*(.8)**.9,places=12)
        opt.step(); sch.step()
        self.assertAlmostEqual(opt.param_groups[-1]['lr'],7.5e-6*(.7)**.9,places=12)
        self.assertTrue(all(not p.requires_grad for p in model.stam.sam.parameters()))

if __name__=='__main__': unittest.main()
