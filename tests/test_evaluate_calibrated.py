import unittest
import numpy as np
from validation.evaluate_calibrated import validate_calibration,check_exact_moment_score,physical_psnr_metrics

class EvaluationCalibrationTests(unittest.TestCase):
    def test_locked_training_only_source_and_exact_moment_score(self):
        split={'train':['a','b'],'val':['c'],'test':['d']};rows=[{'case_id':v,'animal_id':v} for v in 'abcd']
        c={'kind':'coarse_prior_calibration','host_sha256':'host','normalization_scale':.02,'protocol':{'manifest_sha256':'m','split_sha256':'s','train_case_ids':['a','b'],'val_case_ids':['c'],'train_count':2,'val_count':1},'summary':{'validation':{'scans':[{'case_id':'c','corrected_psnr_db':31.2}]}}}
        validate_calibration(c,'host','m','s',rows,split,.02)
        check_exact_moment_score(c,'c',31.200001)
        with self.assertRaisesRegex(ValueError,'moment'):check_exact_moment_score(c,'c',31.21)
        c['protocol']['train_case_ids']=['a','d']
        with self.assertRaisesRegex(ValueError,'training'):validate_calibration(c,'host','m','s',rows,split,.02)
    def test_physical_psnr_is_exact_masked_unclipped_mse(self):
        p=np.arange(2*3*11*13,dtype='float32').reshape(2,3,11,13)*.0002;gt=p+.001;valid=np.ones_like(p,bool);valid[:,0,:2,:]=False
        m=physical_psnr_metrics(p,gt,valid,.05);actual=np.mean((p.astype('float64')-gt.astype('float64'))[valid]**2)
        self.assertEqual(m['valid_voxels'],int(valid.sum()));self.assertAlmostEqual(m['mse'],actual,places=14);self.assertAlmostEqual(m['psnr_db'],10*np.log10(.05**2/actual),places=10)
if __name__=='__main__':unittest.main()
