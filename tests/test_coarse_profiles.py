import unittest
import numpy as np
from validation.coarse_profiles import coarse_observable_features,coarse_error_moments


class CoarseProfileTests(unittest.TestCase):
    def test_features_and_exact_partial_block_moments(self):
        rng=np.random.default_rng(9);p=rng.normal(.02,.002,(3,5,7,9)).astype('float32');f=p+.001;r=p.mean(0);mask=np.ones_like(p,dtype=bool);mask[:,4,-1,-1]=False
        names,x=coarse_observable_features(p,f,r,.02,(2,4,4));self.assertEqual(x.shape,(3,2,3,len(names)));self.assertTrue(np.isfinite(x).all())
        gt=p+.002;n,b,s=coarse_error_moments(p,gt,mask,.02,(2,4,4));self.assertEqual(int(n.sum()),int(mask.sum()));np.testing.assert_allclose(b[n>0],-.1,rtol=1e-5)
        self.assertAlmostEqual(float(s.sum()/n.sum()),.01,places=6);self.assertLess(float((s-n*b*b).sum()),1e-8)

if __name__=='__main__':unittest.main()
