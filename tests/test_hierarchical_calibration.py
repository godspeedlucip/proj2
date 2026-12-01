import unittest
import numpy as np
from validation.coarse_calibration import CoarseProfile,expand_block_delta,coarse_mse
from validation.hierarchical_calibration import coarsen_profile,pool_features,fit_coarse_to_fine,predict_coarse_to_fine
from validation.axial_calibration import Profile


class HierarchyTests(unittest.TestCase):
    def test_odd_grid_moments_match_exact_expansion(self):
        rng=np.random.default_rng(26);shape=(5,3,4);x=rng.normal(size=(*shape,5)).astype(np.float32);n=rng.integers(2,40,size=shape);b=rng.normal(size=shape)*.1;s=n*(.03+b*b);p=CoarseProfile('s','g',x,n,b,s)
        q=coarsen_profile(p,(2,2,2));self.assertEqual(q.bias.shape,(3,2,2));self.assertEqual(q.counts.sum(),p.counts.sum());self.assertAlmostEqual(q.sse.sum(),p.sse.sum());np.testing.assert_array_equal(q.features,pool_features(x,(2,2,2)))
        d=rng.normal(size=q.bias.shape)*.1;np.testing.assert_allclose(coarse_mse(q,d),coarse_mse(p,expand_block_delta(d,(2,2,2),shape)),rtol=1e-12)

    def test_real_train_dispatch_tiny(self):
        import torch
        torch.set_num_threads(1);rng=np.random.default_rng(42);names=['host_mean','fdk_mean','prior_mean','relative_z','host_minus_prior'];shape=(5,3,4);coarse=[];axial=[]
        for i in range(2):
            x=rng.normal(size=(*shape,5)).astype(np.float32);n=np.full(shape,32);b=x[...,0]*.03;s=n*(.02+b*b);c=CoarseProfile(str(i),str(i),x,n,b,s);a=Profile(str(i),str(i),rng.normal(size=(shape[0],5)),n.sum((1,2)),(n*b).sum((1,2))/n.sum((1,2)),s.sum((1,2)));coarse.append(c);axial.append(a)
        model=fit_coarse_to_fine(coarse,axial,names,names,factor=(2,2,2),coarse_epochs=1,epochs=1,width=8,device='cpu');d=predict_coarse_to_fine(model,axial[0].features,coarse[0].features);self.assertEqual(d.shape,shape);self.assertTrue(np.isfinite(d).all())
        from validation.hybrid_calibration import predict_hybrid
        np.testing.assert_allclose(predict_hybrid({'method':'hybrid','axial':{'method':'identity'},'spatial':model},axial[0].features,coarse[0].features),d)

if __name__=='__main__':unittest.main()
