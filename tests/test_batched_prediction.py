import unittest
import numpy as np
import torch
from validation.batched_prediction import predict_volume_batched
from rstar4d.inference.sliding_window import predict_volume


class Echo(torch.nn.Module):
    stage=2
    def forward(self,x):return .7*x[:,:1]+.3*x[:,1:2]


class BatchedPredictionTests(unittest.TestCase):
    def test_batched_same_tiles_padding_and_accumulation(self):
        rng=np.random.default_rng(7);c=rng.random((3,7,25,27),dtype=np.float32);p=rng.random((7,25,27),dtype=np.float32);m=Echo();norm={'scale':.02,'offset':0.}
        kwargs={'tile':(4,16,16),'overlap':(2,8,8),'device':'cpu','amp':False}
        a=predict_volume(m,c,p,norm,**kwargs);b=predict_volume_batched(m,c,p,norm,batch_size=5,**kwargs)
        np.testing.assert_allclose(a,b,rtol=0,atol=0)

if __name__=='__main__':unittest.main()
