import unittest
from pathlib import Path
from validation.evaluate_validation import parse_spec, paired_delta, input_psnr, assert_reusable_baseline, matching_reusable_labels
import numpy as np

class FullValidationTests(unittest.TestCase):
    def test_labeled_checkpoint(self):
        self.assertEqual(parse_spec('v2=/tmp/epoch_0003.pt'),('v2',Path('/tmp/epoch_0003.pt')))
        for bad in ('missing','../other=/tmp/model.pt','/root=/tmp/model.pt','x='):
            with self.assertRaises(ValueError): parse_spec(bad)

    def test_input_psnr_uses_valid_voxels_and_static_broadcast(self):
        gt=np.zeros((2,2,2,2),np.float32); valid=np.zeros_like(gt,dtype=bool); valid[:,:1]=True
        cbct=np.full_like(gt,2.); prior=np.ones(gt.shape[1:],np.float32)
        cbct[:,1]=100.; prior[1]=100.
        result=input_psnr(cbct,prior,gt,valid,4.)
        self.assertAlmostEqual(result['phase_fdk_psnr_db'],10*np.log10(4.))
        self.assertAlmostEqual(result['static_prior_psnr_db'],10*np.log10(16.))

    def test_reuse_requires_identical_metric_scope_and_parent(self):
        a={'scope':'full_validation_volumes','split_sha256':'split','manifest_sha256':'data','tile_zyx':[16,128,128],
           'overlap_zyx':[8,64,64],'precision':'cuda_amp','metric_config':{'window':[0,.05]},'psnr_data_range_mm_inverse':.05,
           'aggregation':'scan_equal','case_ids':['a','b'],'checkpoints':{'stam':{'sha256':'parent'},'one':{'sha256':'x'}}}
        b={**a,'checkpoints':{'stam':{'sha256':'parent'},'two':{'sha256':'y'}}}
        assert_reusable_baseline(a,b)
        self.assertEqual(matching_reusable_labels(a,b),['stam'])
        c={**a,'checkpoints':{'stam':{'sha256':'parent'},'one':{'sha256':'x'},'two':{'sha256':'y'}}}
        self.assertEqual(matching_reusable_labels(a,c),['one','stam'])
        self.assertEqual(matching_reusable_labels(a,{**c,'checkpoints':{**c['checkpoints'],'one':{'sha256':'different'}}}),['stam'])
        with self.assertRaises(ValueError):assert_reusable_baseline(a,{**b,'overlap_zyx':[0,0,0]})
        with self.assertRaises(ValueError):assert_reusable_baseline(a,{**b,'checkpoints':{'stam':{'sha256':'other'}}})

    def test_delta_equal_scan_and_reject_wrong_identity(self):
        parent={'a':{'psnr_db':30.,'source_sha256':'x','phases':10},'b':{'psnr_db':20.,'source_sha256':'y','phases':11}}
        candidate={'a':{'psnr_db':33.,'source_sha256':'x','phases':10},'b':{'psnr_db':21.,'source_sha256':'y','phases':11}}
        self.assertEqual(paired_delta(parent,candidate),{'scan_equal_delta_psnr_db':2.,'per_scan_delta_psnr_db':{'a':3.,'b':1.}})
        with self.assertRaises(ValueError): paired_delta(parent,{'a':candidate['a']})
        candidate['b']['source_sha256']='z'
        with self.assertRaises(ValueError): paired_delta(parent,candidate)

if __name__=='__main__': unittest.main()
