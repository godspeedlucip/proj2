import tempfile,unittest,json
from pathlib import Path
from unittest.mock import patch
import h5py
import numpy as np
import torch
from tests.test_data import fixture
from rstar4d.data.contracts import write_manifest
from rstar4d.models import create_model
from rstar4d.training.checkpoint import atomic_save
from rstar4d.utils.io import sha256
from rstar4d.cli import main
from validation.collect_axial_profiles import observable_profiles


class GlobalPriorInferenceTests(unittest.TestCase):
    def test_cli_calibration_uses_observable_volumes_and_records_identity(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);row=fixture(root,10,'p10','case10',shape=(3,17,19));manifest=root/'manifest.jsonl';write_manifest(manifest,[row]);model=create_model(2,stam={'mode':'off'});ck=root/'host.pt';atomic_save(ck,{'schema_version':1,'checkpoint_kind':'weights','stage':2,'model_profile':'official_v1','normalization':{'scale':.02,'offset':0},'intensity_domain':'mu','state_dict':model.state_dict()})
            with h5py.File(row['path']) as f:
                host=np.asarray(f['cbct'],dtype=np.float32);prior=np.asarray(f['prior'],dtype=np.float32)
            names,_=observable_profiles(host,host,prior,.02,4);artifact=root/'calibration.pt';atomic_save(artifact,{'kind':'axial_prior_calibration','host_sha256':sha256(ck),'normalization_scale':.02,'feature_names':names,'model':{'method':'identity'}})
            out=root/'pred';args=['infer','--checkpoint',str(ck),'--manifest',str(manifest),'--out',str(out),'--split-name','all','--tile','16','128','128','--overlap','8','64','64','--device','cpu','--fp32','--global-calibration',str(artifact)]
            with patch('rstar4d.inference.predict.predict_volume',return_value=host.copy()):self.assertEqual(main(args),0)
            with h5py.File(out/'case10'/'prediction.h5') as f:
                np.testing.assert_array_equal(f['prediction'][:],host);meta=json.loads(f.attrs['metadata_json'])
            self.assertEqual(meta['inference']['global_calibration']['sha256'],sha256(artifact));record=json.loads((out/'manifest.jsonl').read_text());self.assertEqual(record['global_calibration_sha256'],sha256(artifact))
            from rstar4d.inference.global_prior import load_global_calibration
            with self.assertRaisesRegex(ValueError,'host'):
                load_global_calibration(artifact,'bad',{'scale':.02,'offset':0},'tiled',(16,128,128),(8,64,64))


if __name__=='__main__':unittest.main()
