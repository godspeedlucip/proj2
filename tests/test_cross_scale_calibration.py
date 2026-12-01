import unittest
import numpy as np
import torch
from validation.axial_calibration import Profile
from validation.coarse_calibration import CoarseProfile
from validation.cross_scale_calibration import CrossScalePriorCalibration,fit_cross_scale,predict_cross_scale
from validation.hybrid_calibration import predict_hybrid


class CrossScaleCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.coarse_names=['host_mean','fdk_mean','prior_mean','relative_z','host_minus_prior']
        self.axis_names=['host_mean','fdk_mean','prior_mean','relative_z','host_minus_prior_mean']
        self.shape=(5,3,4);self.rng=np.random.default_rng(71)

    def test_zero_head_and_axial_geometry(self):
        net=CrossScalePriorCalibration(self.coarse_names,self.axis_names,width=8)
        x=torch.randn(2,5,*self.shape);a=torch.randn(2,5,self.shape[0]);y=net(x,a)
        self.assertEqual(tuple(y.shape),(2,*self.shape));self.assertTrue(torch.equal(y,torch.zeros_like(y)))
        with self.assertRaises(ValueError):net(x,a[...,:-1])

    def test_pyramid_preserves_odd_grid_and_identity(self):
        net=CrossScalePriorCalibration(self.coarse_names,self.axis_names,width=8,pyramid=True)
        x=torch.randn(2,5,*self.shape);a=torch.randn(2,5,self.shape[0]);y=net(x,a)
        self.assertEqual(tuple(y.shape),(2,*self.shape));self.assertTrue(torch.equal(y,torch.zeros_like(y)))
        y.sum().backward();self.assertIsNotNone(net.head.weight.grad)

    def test_train_predict_and_hybrid_dispatch(self):
        coarse=[];axis=[]
        for i in range(2):
            x=self.rng.normal(size=(*self.shape,5)).astype('float32');a=self.rng.normal(size=(self.shape[0],5));n=np.full(self.shape,32);b=x[...,0]*.03;s=n*(.02+b*b)
            coarse.append(CoarseProfile(str(i),str(i),x,n,b,s));axis.append(Profile(str(i),str(i),a,n.sum((1,2)),(n*b).sum((1,2))/n.sum((1,2)),s.sum((1,2))))
        torch.set_num_threads(1)
        model=fit_cross_scale(coarse,axis,self.coarse_names,self.axis_names,epochs=2,width=8,device='cpu')
        d=predict_cross_scale(model,axis[0].features,coarse[0].features);self.assertEqual(d.shape,self.shape);self.assertTrue(np.isfinite(d).all());self.assertGreater(float(np.abs(d).mean()),0)
        h={'method':'hybrid','axial':{'method':'identity'},'spatial':model};np.testing.assert_allclose(predict_hybrid(h,axis[0].features,coarse[0].features),d)
        ens={'method':'ensemble','members':[h,h],'weights':[.5,.5]};np.testing.assert_allclose(predict_hybrid(ens,axis[0].features,coarse[0].features),d)


if __name__=='__main__':unittest.main()
