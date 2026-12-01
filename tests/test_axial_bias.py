import unittest
import numpy as np
from validation.inspect_axial_bias import axial_statistics


class AxialBiasTests(unittest.TestCase):
    def test_per_slice_common_bias_removable(self):
        gt=np.ones((3,5,4,4),np.float32)*.02;pred=gt+np.arange(5,dtype=np.float32)[None,:,None,None]*.001
        mask=np.ones_like(gt,dtype=bool);prior=gt[0];raw=gt.copy()
        r=axial_statistics(pred,raw,prior,gt,mask,.05)
        self.assertAlmostEqual(r['slice_bias_error_fraction'],1.,places=6)
        self.assertGreater(r['slice_bias_oracle_psnr_db'],90.)
        self.assertAlmostEqual(r['slices'][-1]['host_bias'],.004,places=6)

    def test_varying_error_not_absorbed_by_shared_bias(self):
        gt=np.zeros((2,6,4,4),np.float32);pred=gt.copy();pred[0]+= .01;pred[1]-=.01
        r=axial_statistics(pred,gt,gt[0],gt,np.ones_like(gt,dtype=bool),.05)
        self.assertAlmostEqual(r['slice_bias_error_fraction'],0.,places=8)
        self.assertAlmostEqual(r['host_psnr_db'],r['slice_bias_oracle_psnr_db'],places=6)
        self.assertGreater(r['phase_slice_bias_oracle_psnr_db'],90.)

if __name__=='__main__':unittest.main()
