import unittest,tempfile
from pathlib import Path
import numpy as np
from rstar4d.utils.io import sha256
from validation.evaluate_global_residual import load_val_map
class DirectGlobalResidualTests(unittest.TestCase):
    def test_verified_final_train_prediction_field_only(self):
        with tempfile.TemporaryDirectory() as d:
            r=Path(d);f=r/'map.npz';x=np.zeros((3,2,2),'float32');np.savez_compressed(f,delta=x,shape_zyx=[5,8,8],block_zyx=[2,4,4],source_sha256=np.asarray('source'))
            entry={'case_id':'v','split':'val','fold':None,'source_sha256':'source','map':f.name,'sha256':sha256(f)};row={'case_id':'v','sha256':'source','shape':[10,5,8,8]}
            d,block=load_val_map(r,entry,row,(2,4,4));np.testing.assert_array_equal(d,x);self.assertEqual(block,(2,4,4))
            entry['split']='train'
            with self.assertRaisesRegex(ValueError,'validation'):load_val_map(r,entry,row,(2,4,4))
if __name__=='__main__':unittest.main()
