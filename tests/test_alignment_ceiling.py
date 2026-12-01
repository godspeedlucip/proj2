import unittest
import torch
from validation.inspect_alignment_ceiling import box_gain, diagnostic, temporal_neighbor


class AlignmentCeilingTests(unittest.TestCase):
    def test_two_band_box_constrained_solution(self):
        a=torch.tensor([1.,1.,1.]);b=torch.tensor([0.,.5,0.]);c=torch.tensor([1.,1.,1.])
        d=torch.tensor([-.3,-1.4,.2]);e=torch.tensor([-.7,-.8,.3])
        gain=box_gain(a,b,c,d,e)
        expected=torch.tensor([.3**2+.7**2, 1.4*2-1+(.8-.5)**2, 0.])
        torch.testing.assert_close(gain,expected)

    def test_temporal_and_spatial_oracle_and_error_decomposition(self):
        torch.manual_seed(7)
        base=torch.rand(3,2,6,6);prior=base.roll(1,0)
        target=torch.cat((prior[...,1:],prior[...,-1:]),-1)
        mask=torch.ones_like(base,dtype=torch.bool)
        r=diagnostic(base,prior,target,mask,1.,block=(2,6,6),xy=1,zshift=0,cyclic=True)
        self.assertGreater(r['prior_3d_shift_oracle_psnr_db'],90)
        self.assertGreater(r['temporal_shift_oracle_psnr_db'],90)
        self.assertAlmostEqual(r['temporal_common_error_fraction']+r['temporal_varying_error_fraction'],1.,places=5)
        self.assertGreaterEqual(r['prior_3d_shift_two_band_oracle_psnr_db']+1e-3,r['prior_3d_shift_oracle_psnr_db'])

    def test_ordered_states_do_not_wrap(self):
        v=torch.tensor([1,2,3]);torch.testing.assert_close(temporal_neighbor(v,1,False),torch.tensor([1,1,2]));torch.testing.assert_close(temporal_neighbor(v,-1,False),torch.tensor([2,3,3]))

if __name__=='__main__':unittest.main()
