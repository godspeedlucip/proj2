import unittest
import torch
from validation.inspect_host_matching import matching_ceiling


class HostMatchingTests(unittest.TestCase):
    def test_host_selected_alignment_never_exceeds_gt_selected_ceiling(self):
        torch.manual_seed(8)
        base=torch.rand(3,2,6,8);prior=torch.rand_like(base);gt=torch.rand_like(base);mask=torch.ones_like(base,dtype=torch.bool)
        r=matching_ceiling(base,prior,gt,mask,peak=1.,block=(2,3,4),xy=1,zshift=0)
        for k in ('host_mse_oracle_psnr_db','host_ncc_oracle_psnr_db','host_mse_static_oracle_psnr_db','host_ncc_temporal_oracle_psnr_db'):
            self.assertGreaterEqual(r[k]+1e-5,r['parent_psnr_db']);self.assertLessEqual(r[k],r['gt_geometry_and_gate_oracle_psnr_db']+1e-5)
        self.assertEqual(r['valid_voxels'],int(mask.sum()));self.assertTrue(all(torch.isfinite(torch.tensor(x)) for x in r['mse'].values()))

    def test_constant_reference_is_finite_with_empty_local_blocks(self):
        base=torch.zeros(2,1,5,7);prior=torch.ones_like(base);gt=prior*.3;mask=torch.ones_like(base,dtype=torch.bool);mask[:,:,:2,:2]=False
        r=matching_ceiling(base,prior,gt,mask,peak=1.,block=(1,2,3),xy=1,zshift=0)
        self.assertGreater(r['host_mse_static_oracle_psnr_db'],90.)
        self.assertGreater(r['host_ncc_static_oracle_psnr_db'],90.)

if __name__=='__main__':unittest.main()
