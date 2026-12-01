import unittest
import torch
from validation.pretrain_native_residual import RawNativeResidual
from rstar4d.models.pida_native_residual_v7 import PyramidPIDANormalizedResidual


class RawResidualTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_initial_exact_parent_and_phase_mean(self):
        torch.manual_seed(4);m=RawNativeResidual();x=torch.rand(1,2,3,3,13,15);x[:,1]=x[:,1,:1];base=torch.rand(1,1,3,3,13,15)
        pred,aux=m(x,base);torch.testing.assert_close(pred,base);self.assertEqual(aux['phase_residual'].shape,base.shape)
        self.assertEqual(float(aux['phase_residual'].mean(2).abs().max()),0.)
        self.assertEqual(float(m.common_net.prior_stem.conv1.weight[:,5:].abs().sum()),0.)
        self.assertEqual(float(m.phase_net.stem.conv1.weight[:,:16].abs().sum()),0.)

    def test_weights_fit_v7_native_branch(self):
        m=RawNativeResidual();p=PyramidPIDANormalizedResidual(12.,16,2).output_refiner
        p.common_net.load_state_dict(m.common_net.state_dict(),strict=True);p.phase_net.load_state_dict(m.phase_net.state_dict(),strict=True)

if __name__=='__main__':unittest.main()
