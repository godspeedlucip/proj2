import unittest
import numpy as np
from validation.axial_calibration import Profile
from validation.coarse_calibration import CoarseProfile,coarse_mse,coarse_psnr
from validation.hybrid_calibration import block_axial_profile,after_correction,fit_hybrid,fit_hybrid_neural,predict_hybrid

class HybridCalibrationTests(unittest.TestCase):
    def test_exact_axial_label_aggregation_and_residual_moments(self):
        feat=np.arange(10).reshape(5,2);n=np.arange(5)+1.;b=np.linspace(-.1,.1,5);s=n*(b*b+.01);p=Profile('c','g',feat,n,b,s);a=block_axial_profile(p,2)
        self.assertEqual(a.features.shape,(3,2));self.assertAlmostEqual(a.counts.sum(),n.sum());self.assertAlmostEqual(a.sse.sum(),s.sum());self.assertAlmostEqual(float((a.bias*a.counts).sum()),float((b*n).sum()))
        q=CoarseProfile('c','g',np.zeros((3,2,2,1)),np.full((3,2,2),5.),np.full((3,2,2),.1),np.full((3,2,2),.1));d=np.broadcast_to(np.array([-.05,.03,.1])[:,None,None],q.bias.shape);r=after_correction(q,d);e=np.full_like(d,-.03)
        self.assertAlmostEqual(coarse_mse(r,e),coarse_mse(q,d+e),places=10)
    def test_hybrid_generalizes_independent_axial_and_spatial_bias(self):
        aps=[];cps=[];rng=np.random.default_rng(7)
        for i in range(7):
            z=np.linspace(-1,1,6);ax=np.stack((z,np.full(6,i*.1)),1);sp=rng.normal(0,.1,(6,4,5));bias=.05*z[:,None,None]+.7*sp;n=np.full(bias.shape,20.);s=n*(bias*bias+.0003)
            aps.append(Profile(str(i),str(i),ax,n.sum((1,2)),(n*bias).sum((1,2))/n.sum((1,2)),s.sum((1,2))))
            cps.append(CoarseProfile(str(i),str(i),sp[...,None],n,bias,s))
        m=fit_hybrid(aps[:6],cps[:6],axial_alpha=.01,coarse_alpha=.01);d=predict_hybrid(m,aps[6].features,cps[6].features)
        self.assertEqual(d.shape,cps[6].bias.shape);self.assertGreater(coarse_psnr(cps[6],d)-coarse_psnr(cps[6],np.zeros_like(d)),8.)
    def test_hybrid_neural_restores_shape_and_finite_field(self):
        aps=[];cps=[];rng=np.random.default_rng(3);names=['relative_z','host_mean','fdk_mean','prior_mean']
        for i in range(3):
            f=rng.normal(size=(4,3,3,4)).astype('float32');b=.025*f[...,1];n=np.full(b.shape,20.);s=n*(b*b+.001)
            aps.append(Profile(str(i),str(i),f.mean((1,2)),n.sum((1,2)),(n*b).sum((1,2))/n.sum((1,2)),s.sum((1,2))));cps.append(CoarseProfile(str(i),str(i),f,n,b,s))
        m=fit_hybrid_neural(aps[:2],cps[:2],names,epochs=2,width=8);d=predict_hybrid(m,aps[2].features,cps[2].features)
        self.assertEqual(d.shape,cps[2].bias.shape);self.assertTrue(np.isfinite(d).all());self.assertEqual(m['spatial']['method'],'neural')
if __name__=='__main__':unittest.main()
