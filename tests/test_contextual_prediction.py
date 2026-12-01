import unittest
import numpy as np
import torch
from rstar4d.inference.sliding_window import predict_volume
from validation.contextual_prediction import predict_volume_context

class Dummy(torch.nn.Module):
    stage=2
    def forward(self,x):return x[:,:1]+.2*x[:,1:2].mean(dim=(-2,-1),keepdim=True)

class ContextualPredictionTests(unittest.TestCase):
    def test_identical_native_context_matches_historical_tiling_and_padding(self):
        rng=np.random.default_rng(3);x=rng.normal(.02,.002,(3,9,25,27)).astype('float32');r=x.mean(0);n={'scale':.02,'offset':0.};tile=(4,16,16);overlap=(2,8,8)
        a=predict_volume(Dummy(),x,r,n,tile=tile,overlap=overlap,device='cpu',amp=False)
        b=predict_volume_context(Dummy(),x,r,n,tile=tile,overlap=overlap,context=tile,device='cpu',amp=False)
        np.testing.assert_array_equal(a,b)
        c=predict_volume_context(Dummy(),x,r,n,tile=tile,overlap=overlap,context=(4,24,24),device='cpu',amp=False)
        self.assertEqual(c.shape,a.shape);self.assertTrue(np.isfinite(c).all());self.assertGreater(float(np.abs(c-a).mean()),0.)
if __name__=='__main__':unittest.main()
