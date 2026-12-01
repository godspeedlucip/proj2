import unittest
import numpy as np
from validation.inspect_prior_utility import oracle_prior_blend

class PriorUtilityTests(unittest.TestCase):
    def test_spatially_varying_prior(self):
        base=np.zeros((2,2,4,4),np.float32);prior=np.ones_like(base);target=np.zeros_like(base);target[:,:,:,2:]=1
        valid=np.ones_like(base,dtype=bool)
        r=oracle_prior_blend(base,prior,target,valid,peak=2.,block=(1,2,2))
        self.assertAlmostEqual(r['global_alpha'],.5)
        self.assertGreater(r['block_oracle_psnr_db'],r['global_oracle_psnr_db'])
        self.assertGreater(r['global_oracle_psnr_db'],r['parent_psnr_db'])
    def test_no_reference_gain(self):
        base=np.ones((2,1,2,2),np.float32);target=np.zeros_like(base);prior=np.ones_like(base)*2;valid=np.ones_like(base,dtype=bool)
        r=oracle_prior_blend(base,prior,target,valid,peak=2.,block=(1,1,1))
        self.assertEqual(r['global_alpha'],0.)
        self.assertAlmostEqual(r['block_oracle_psnr_db'],r['parent_psnr_db'])

if __name__=='__main__':unittest.main()
