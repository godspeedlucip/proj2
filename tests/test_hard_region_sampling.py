import unittest
import numpy as np
from validation.hard_region_sampling import box_sums,patch_candidates,hard_probabilities

class HardRegionSamplingTests(unittest.TestCase):
    def test_box_sums_matches_brute_force(self):
        x=np.arange(5*6*7,dtype='float64').reshape(5,6,7);window=(2,3,4);a=box_sums(x,window)
        for i in range(a.shape[0]):
            for j in range(a.shape[1]):
                for k in range(a.shape[2]):self.assertEqual(a[i,j,k],x[i:i+2,j:j+3,k:k+4].sum())
    def test_hard_patch_candidates_preserve_validity_and_focus_high_error(self):
        block=(2,4,4);patch=(4,8,8);shape=(11,17,17);count=np.full((6,5,5),2*2*4*4,dtype='float64');sse=count*.01;bias=np.full_like(count,.05)
        sse[:2,:2,:2]=count[:2,:2,:2]*.1;count[3:,3:,3:]=0;sse[count==0]=0
        origins,mse,common=patch_candidates(count,bias,sse,shape,2,block,patch,.5)
        self.assertTrue(np.all(origins>=0));self.assertTrue(np.all(origins+np.array(patch)<=np.array(shape)))
        self.assertTrue(np.all(common<=mse+1e-10));p=hard_probabilities(mse)
        self.assertAlmostEqual(float(p.sum()),1.);self.assertGreater(float(p@mse),float(mse.mean())*1.3)
        self.assertTrue(np.array_equal(hard_probabilities(np.ones(4)),np.full(4,.25)))

if __name__=='__main__':unittest.main()
