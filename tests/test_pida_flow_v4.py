import unittest
import copy
import torch
from rstar4d.config import validate_train
from rstar4d.models import create_model,attach_pida,model_from_checkpoint,forward_volume
from rstar4d.models.pida_da import architecture
from rstar4d.models.pida_flow_v4 import centroid_flow,warp_prior,PriorFlowRefiner,PyramidPIDAFlow
from rstar4d.training.trainer import make_optimizer

class PidaFlowV4Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_centroid_matches_paper_kernel_coordinates(self):
        h,w=4,5;centers=torch.arange(h*w).reshape(1,-1);masks=torch.ones(1,9,h,w)*.5
        offsets=torch.zeros(1,18,h,w,requires_grad=True)
        flow=centroid_flow(centers,offsets,masks,h,w)
        torch.testing.assert_close(flow,torch.zeros_like(flow))
        shifted=offsets.detach().clone();shifted[:,0::2]=2.;shifted[:,1::2]=-1.
        flow=centroid_flow(centers,shifted,masks,h,w)
        torch.testing.assert_close(flow[:,0],torch.full_like(flow[:,0],2.));torch.testing.assert_close(flow[:,1],torch.full_like(flow[:,1],-1.))
        centroid_flow(centers,offsets,masks,h,w).sum().backward();self.assertGreater(float(offsets.grad.abs().sum()),0.)

    def test_native_3d_warp_identity_shift_and_gradients(self):
        prior=torch.arange(3*4*5,dtype=torch.float32).reshape(1,1,3,4,5).repeat(1,2,1,1,1)
        flow=torch.zeros(1,3,2,3,4,5,requires_grad=True)
        y=warp_prior(prior,flow);torch.testing.assert_close(y[:,0],prior,atol=1e-5,rtol=1e-6)
        shifted=flow.detach().clone();shifted[:,0]=1;shifted[:,2]=1
        shifted_prior=warp_prior(prior,shifted)[:,0]
        torch.testing.assert_close(shifted_prior[:,:,:-1,:,:-1],prior[:,:,1:,:,1:],atol=1e-5,rtol=1e-6)
        y.square().mean().backward();self.assertGreater(float(flow.grad.abs().sum()),0.)

    def test_direct_refiner_identity_and_learns_gate(self):
        torch.manual_seed(33);refiner=PriorFlowRefiner();source=torch.rand(1,2,2,4,8,8);source[:,1,1]=source[:,1,0];pred=torch.rand(1,1,2,4,8,8)
        a=torch.zeros(1,11,2,2,8,8);a[:,10]=.05
        torch.testing.assert_close(refiner(source,pred,a),pred,atol=0,rtol=0)
        opt=torch.optim.Adam(refiner.parameters(),lr=1e-3)
        for _ in range(3):
            opt.zero_grad();out=refiner(source,pred,a);(out-source[:,1:2]).square().mean().backward();opt.step()
        self.assertGreater(float(refiner.motion_gate.weight.grad[3].abs().sum()),0.)
        self.assertGreater(float(refiner.motion_gate.weight.grad[:3].abs().sum()),0.)

    def test_model_warmstart_and_checkpoint(self):
        cfg=validate_train({'stam':{'mode':'joint','train_policy':'joint_after_warmup','warmup_epochs':1,'lr_ratio':.2},
              'pida_da':{'enabled':True,'version':4,'lr_ratio':5.,'query_chunk_size':16,'plane_batch_size':2}},2)
        torch.manual_seed(1);parent=create_model(2,stam=cfg['stam']).eval();model=copy.deepcopy(parent);attach_pida(model,cfg['pida_da'])
        self.assertIsInstance(model.pida_da,PyramidPIDAFlow)
        x=torch.rand(1,2,2,4,16,16);x[:,1,1]=x[:,1,0]
        with torch.no_grad():torch.testing.assert_close(forward_volume(parent,x),forward_volume(model.eval(),x),atol=1e-6,rtol=1e-5)
        opt=make_optimizer(model,cfg,True)
        for _ in range(3):
            opt.zero_grad();model.train();y=forward_volume(model,x);y.square().mean().backward();opt.step()
        self.assertGreater(float(model.pida_da.scales['1'].da.offset.weight.grad.abs().sum()),0.)
        self.assertGreater(float(model.pida_da.output_refiner.motion_gate.weight.grad.abs().sum()),0.)
        from rstar4d.models.stam import architecture as stam_arch
        ck={'stage':2,'model_profile':'official_v1','config':cfg,'state_dict':model.state_dict(),
            'stam':{'architecture':stam_arch('joint')},'pida_da':architecture(cfg['pida_da'])}
        restored=model_from_checkpoint(ck).eval()
        with torch.no_grad():torch.testing.assert_close(forward_volume(model.eval(),x),forward_volume(restored,x))

if __name__=='__main__':unittest.main()
