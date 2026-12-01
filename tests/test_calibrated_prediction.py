import unittest
import numpy as np
from validation.calibrated_prediction import correction_field, apply_correction
from validation.coarse_profiles import coarse_observable_features,coarse_error_moments
from validation.coarse_calibration import CoarseProfile,coarse_psnr
from validation.collect_axial_profiles import observable_profiles


class CalibratedPredictionTests(unittest.TestCase):
    def test_coarse_transfer_applies_identical_block_field_to_all_phases(self):
        rng=np.random.default_rng(11);p=rng.normal(.02,.003,(3,5,7,9)).astype('float32');f=p-.001;prior=p.mean(0)+.002;scale=.02;block=(2,4,4)
        names,x=coarse_observable_features(p,f,prior,scale,block);model={'method':'prior_transfer','feature_indices':[names.index('host_minus_prior'),names.index('host_minus_fdk')],'static_alpha':.3,'temporal_alpha':.2}
        saved={'kind':'coarse_prior_calibration','feature_names':names,'block_zyx':list(block),'normalization_scale':scale,'model':model}
        delta,geometry=correction_field(saved,p,f,prior);out=apply_correction(p,delta,geometry,scale);self.assertEqual(out.shape,p.shape);self.assertFalse(np.shares_memory(out,p));np.testing.assert_allclose(delta,-(.3*x[...,names.index('host_minus_prior')]+.2*x[...,names.index('host_minus_fdk')]),atol=1e-8)
        np.testing.assert_allclose(out[1]-out[0],p[1]-p[0],atol=3e-9)
        gt=p+.001;valid=np.ones_like(p,dtype=bool);valid[:,4,-1,-1]=False;n,b,s=coarse_error_moments(p,gt,valid,scale,block);pr=CoarseProfile('case','group',x,n,b,s)
        actual=10*np.log10(.05**2/np.mean(((out-gt)[valid]).astype('float64')**2));self.assertAlmostEqual(actual,coarse_psnr(pr,delta),places=4)
    def test_hybrid_observable_field_exact_identity(self):
        p=np.ones((2,5,7,9),dtype='float32')*.02;ax,_=observable_profiles(p,p,p[0],.02,4);coarse,_=coarse_observable_features(p,p,p[0],.02,(2,4,4))
        s={'kind':'hybrid_prior_calibration','feature_names':coarse,'axial_feature_names':ax,'block_zyx':[2,4,4],'normalization_scale':.02,'model':{'method':'hybrid','axial':{'method':'identity'},'spatial':{'method':'identity'}}}
        d,g=correction_field(s,p,p,p[0]);self.assertEqual(d.shape,(3,2,3));np.testing.assert_array_equal(apply_correction(p,d,g,.02),p)
    def test_axial_identity_and_feature_mismatch(self):
        p=np.ones((2,3,5,7),dtype='float32')*.02;names,_=observable_profiles(p,p,p[0],.02,4)
        saved={'kind':'axial_prior_calibration','feature_names':names,'normalization_scale':.02,'model':{'method':'identity'}}
        delta,geometry=correction_field(saved,p,p,p[0]);out=apply_correction(p,delta,geometry,.02,inplace=True);self.assertIs(out,p);self.assertTrue(np.array_equal(delta,np.zeros(3)))
        saved['feature_names']=names[::-1]
        with self.assertRaisesRegex(ValueError,'schema'):correction_field(saved,p,p,p[0])

if __name__=='__main__':unittest.main()
