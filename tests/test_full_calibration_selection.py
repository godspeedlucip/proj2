import unittest
import numpy as np
from validation.axial_calibration import Profile
from validation.coarse_calibration import CoarseProfile
from validation.select_full_calibration import FoldFitter,candidates,score

class FullCalibrationSelectionTests(unittest.TestCase):
    def test_candidate_set_and_direct_hybrid_methods(self):
        rng=np.random.default_rng(4);ax=[];cp=[];names=['relative_z','host_mean','fdk_mean','prior_mean']
        for i in range(5):
            f=rng.normal(size=(4,3,3,4)).astype('float32');b=.05*f[...,1];n=np.full(b.shape,10.);s=n*(b*b+.001)
            cp.append(CoarseProfile(str(i),str(i),f,n,b,s));ax.append(Profile(str(i),str(i),f.mean((1,2)),n.sum((1,2)),(n*b).sum((1,2))/n.sum((1,2)),s.sum((1,2))))
        specs=candidates((1,),(1,));self.assertEqual(len({s['name'] for s in specs}),len(specs));f=FoldFitter(cp[:4],ax[:4],names,'cpu')
        for spec in specs:
            m=f.fit(spec);r=score(spec,m,cp[4:],ax,'cpu');self.assertTrue(np.isfinite(r['scan_equal_mean']['corrected_psnr_db']))
            if spec['name']=='identity':self.assertEqual(r['scan_equal_mean']['delta_psnr_db'],0.)
            if spec['name']=='ridge_0.01':self.assertGreater(r['scan_equal_mean']['delta_psnr_db'],1.)
if __name__=='__main__':unittest.main()
