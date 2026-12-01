import unittest
import numpy as np
from validation.collect_axial_profiles import observable_profiles,profile_labels


class AxialProfileTests(unittest.TestCase):
    def test_observable_features_and_label_separation(self):
        rng=np.random.default_rng(3);p=rng.normal(.02,.002,(3,5,8,8)).astype('float32');c=p+.001;q=p.mean(0)
        names,f=observable_profiles(p,c,q,.02);self.assertEqual(f.shape,(5,len(names)));self.assertTrue(np.isfinite(f).all())
        gt=p+.002;mask=np.ones_like(p,dtype=bool);count,bias,sse=profile_labels(p,gt,mask,.02)
        np.testing.assert_allclose(bias,-.1,rtol=1e-5,atol=1e-6);np.testing.assert_allclose(sse/count,.01,rtol=1e-5)
        mask[:,0]=False;n,b,s=profile_labels(p,gt,mask,.02);self.assertEqual(n[0],0);self.assertEqual(b[0],0.);self.assertEqual(s[0],0.)

if __name__=='__main__':unittest.main()
