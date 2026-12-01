import unittest
import torch
from validation.spatial_tta import transform_xy,inverse_xy,dihedral_group,ensemble_prediction

class SpatialTTATests(unittest.TestCase):
    def test_all_eight_transforms_are_invertible_and_preserve_tz(self):
        a=torch.arange(2*3*4*5*7).view(2,3,4,5,7)
        for k,flip in dihedral_group():
            y=transform_xy(a,k,flip);self.assertEqual(y.shape[:-2],a.shape[:-2]);self.assertTrue(torch.equal(inverse_xy(y,k,flip),a))
        self.assertEqual(len({tuple(transform_xy(a,k,f).flatten().tolist()) for k,f in dihedral_group()}),8)
    def test_equivariant_predictor_is_unchanged_by_tta(self):
        x=torch.randn(1,2,5,3,8,8);out=ensemble_prediction(lambda a:a[:,:1]*2,x)
        torch.testing.assert_close(out['identity'],x[:,:1]*2);torch.testing.assert_close(out['flips4'],out['identity']);torch.testing.assert_close(out['dihedral8'],out['identity'])

if __name__=='__main__':unittest.main()
