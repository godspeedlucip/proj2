import copy
import unittest
import torch
from rstar4d.config import validate_train
from rstar4d.models import create_model,model_from_checkpoint,forward_volume
from rstar4d.models.stam import architecture as stam_arch
from rstar4d.models.pida_da import architecture
from validation.compose_checkpoint import extract_host,compose_payload

class ComposeCheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def fixture(self,version):
        cfg=validate_train({'stam':{'mode':'joint'},'pida_da':{'enabled':True,'version':version,'plane_batch_size':2}},2)
        model=create_model(2,stam=cfg['stam'],pida_da=cfg['pida_da']).eval()
        payload={'schema_version':1,'checkpoint_kind':'training','stage':2,'model_profile':'official_v1','completed_epoch':2,'config':cfg,
             'state_dict':model.state_dict(),'stam':{'architecture':stam_arch('joint')},'pida_da':architecture(cfg['pida_da']),
             'data_snapshot':{'fixture':True},'split':{'train':['a'],'val':['b'],'test':['c']},'normalization':{'scale':.02,'offset':0.},
             'intensity_domain':'mu','calibration_application':'none','parent_checkpoint_sha256':'same'}
        return model,payload
    def test_extract_matches_da_disabled(self):
        torch.manual_seed(1);model,payload=self.fixture(2);host=extract_host(payload)
        self.assertFalse(host['pida_da']['enabled']);self.assertFalse(any(k.startswith('pida_da.') or k.endswith('.pida_weight') for k in host['state_dict']))
        restored=model_from_checkpoint(host).eval();x=torch.rand(1,2,2,4,16,16)
        def zero(source,features,scale):
            b,_,t,z,h,w=features.shape;return features.new_zeros(b,model.pida_da.scales[str(scale)].out_channels,t,z,h,w)
        model.pida_da.forward_scale=zero
        with torch.no_grad():torch.testing.assert_close(forward_volume(restored,x),forward_volume(model,x),atol=1e-6,rtol=1e-5)
    def test_composition_preserves_head_and_replaces_host(self):
        torch.manual_seed(1);_,h=self.fixture(2);torch.manual_seed(3);_,p=self.fixture(4)
        merged=compose_payload(h,p)
        for k,v in merged['state_dict'].items():torch.testing.assert_close(v,p['state_dict'][k] if k.startswith('pida_da.') else h['state_dict'][k],atol=0,rtol=0)
        self.assertIsNotNone(model_from_checkpoint(merged));self.assertEqual(merged['checkpoint_kind'],'weights')
        bad=copy.deepcopy(p);bad['data_snapshot']={'fixture':False}
        with self.assertRaises(ValueError):compose_payload(h,bad)

if __name__=='__main__':unittest.main()
