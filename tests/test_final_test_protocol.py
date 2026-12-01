import unittest
from validation.evaluate_final_test import validate_selection
class FinalTestProtocolTests(unittest.TestCase):
    def test_final_selection_locks_validation_not_test_and_exact_artifacts(self):
        metric={'window':[0,.05]};ids=[str(i) for i in range(6)]
        p={'scope':'direct_full_validation_volumes','manifest_sha256':'m','split_sha256':'s','host_sha256':'h','calibration_sha256':'c','local_sha256':'l',
           'case_ids':ids,'tile_zyx':[16,128,128],'overlap_zyx':[8,64,64],'metric_config':metric,'aggregation':'scan_equal','wide_input_context_zyx':[16,192,192],
           'labels':['host','pida_calibrated','host_wide_calibrated']}
        v={'scope':'direct full validation, NOT test','scans':6,'phases':61,'protocol':p,'scan_equal_mean':{'host':{'psnr_db':30.},'pida_calibrated':{'psnr_db':32.},'host_wide_calibrated':{'psnr_db':32.5}}}
        self.assertEqual(validate_selection(v,'host_wide_calibrated','h','c','l','m','s',ids,metric),(16,192,192))
        self.assertIsNone(validate_selection(v,'pida_calibrated','h','c','l','m','s',ids,metric))
        with self.assertRaisesRegex(ValueError,'artifact'):validate_selection(v,'pida_calibrated','h','wrong','l','m','s',ids,metric)
        v['scope']='test'
        with self.assertRaisesRegex(ValueError,'validation'):validate_selection(v,'pida_calibrated','h','c','l','m','s',ids,metric)
if __name__=='__main__':unittest.main()
