import unittest
import torch
from validation.inspect_common_prior import common_prior_ceiling


class CommonPriorTests(unittest.TestCase):
    def test_common_correction_removes_shared_error_only(self):
        gt=torch.ones(3,2,5,7)*.4;gt[0]+=.1;gt[2]-=.1
        base=torch.zeros_like(gt);prior=torch.ones_like(gt)*.4;fdk=prior.clone();mask=torch.ones_like(gt,dtype=torch.bool)
        r=common_prior_ceiling(base,prior,fdk,gt,mask,peak=1.,block=(2,5,7),xy=0,zshift=0)
        expected=float(((gt-gt.mean(0,keepdim=True)).square()).mean())
        self.assertAlmostEqual(r['mse']['common_prior_raw_oracle_psnr_db'],expected,places=6)
        self.assertAlmostEqual(r['mse']['perfect_common_oracle_psnr_db'],expected,places=6)

    def test_prior_equal_mean_no_improvement(self):
        torch.manual_seed(1);base=torch.rand(3,2,4,5);gt=base+.1;prior=base.mean(0,keepdim=True).expand_as(base);mask=torch.ones_like(gt,dtype=torch.bool)
        r=common_prior_ceiling(base,prior,prior,gt,mask,peak=1.,block=(2,4,5),xy=0,zshift=0)
        self.assertAlmostEqual(r['parent_psnr_db'],r['common_prior_raw_oracle_psnr_db'],places=5)
        self.assertGreater(r['common_error_fraction'],.99999)

if __name__=='__main__':unittest.main()
