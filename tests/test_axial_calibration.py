import unittest
import tempfile
import json
from pathlib import Path
import numpy as np
import torch
from validation.axial_calibration import Profile,corrected_psnr,group_folds,fit_ridge,predict_calibration,AxialPriorCalibration,run
from rstar4d.utils.io import atomic_json,sha256


def make_profile(i):
    z=np.linspace(0,1,20,dtype=np.float64);x=np.stack((z,np.full_like(z,i/10)),1);bias=.2*z-.04;count=np.full(len(z),10.);sse=count*(bias*bias+.002)
    return Profile(f'case{i}',f'group{i//2}',x,count,bias,sse)


class CalibrationTests(unittest.TestCase):
    def test_moments_equal_actual_voxel_mse(self):
        e=np.array([[.1,.3],[-.2,.4]]);count=np.array([2.,2.]);bias=e.mean(1);sse=(e*e).sum(1);delta=np.array([-.1,.05])
        p=Profile('a','g',np.zeros((2,1)),count,bias,sse)
        actual=10*np.log10(2.5**2/np.mean((e+delta[:,None])**2));self.assertAlmostEqual(corrected_psnr(p,delta),actual,places=10)

    def test_group_folds_no_subject_leakage(self):
        profiles=[make_profile(i) for i in range(12)];folds=group_folds(profiles,3);seen=[]
        for tr,va in folds:
            self.assertFalse({p.group for p in tr}&{p.group for p in va});seen.extend(p.case_id for p in va)
        self.assertCountEqual(seen,[p.case_id for p in profiles])

    def test_ridge_generalizes_known_axial_bias(self):
        p=[make_profile(i) for i in range(8)];model=fit_ridge(p[:6],alpha=.01,iterations=3);delta=predict_calibration(model,p[7].features)
        self.assertGreater(corrected_psnr(p[7],delta)-corrected_psnr(p[7],np.zeros_like(p[7].bias)),2.)

    def test_neural_zero_initialization_and_gradient(self):
        names=['relative_z','host_mean','fdk_mean','prior_mean','host_phase_mean_std'];m=AxialPriorCalibration(names,width=16)
        x=torch.randn(1,len(names),31);out=m(x);self.assertEqual(out.shape,(1,31));self.assertEqual(float(out.abs().sum()),0.)
        (out-.1).square().mean().backward();self.assertGreater(float(m.head.weight.grad.abs().sum()),0.)

    def test_end_to_end_train_cv_and_validation_artifact(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);profiles=[make_profile(i) for i in range(14)];tr=profiles[:8];va=profiles[8:];manifest=root/'manifest.jsonl';split=root/'split.json'
            manifest.write_text(''.join(json.dumps({'case_id':p.case_id,'animal_id':p.case_id,'biological_animal_id':p.group,'sha256':'src-'+p.case_id})+'\n' for p in profiles))
            atomic_json(split,{'train':[p.case_id for p in tr],'val':[p.case_id for p in va],'test':[]});data=root/'profiles';names=['relative_z','host_mean']
            for label,items in [('train',tr),('val',va)]:
                folder=data/label;cases=folder/'cases';cases.mkdir(parents=True)
                atomic_json(folder/'protocol.json',{'split':label,'manifest_sha256':sha256(manifest),'checkpoint_sha256':'host','tile_zyx':[16,128,128],
                    'overlap_zyx':[8,64,64],'normalization':{'scale':.02,'offset':0.},'feature_stride_xy':4,'case_ids':[p.case_id for p in items]})
                for p in items:atomic_json(cases/f'{p.case_id}.json',{'case_id':p.case_id,'split':label,'source_sha256':'src-'+p.case_id,'checkpoint_sha256':'host',
                    'feature_names':names,'features':p.features.tolist(),'valid_counts':p.counts.tolist(),'host_bias_normalized':p.bias.tolist(),'host_sse_normalized':p.sse.tolist(),
                    'host_psnr_db':corrected_psnr(p,np.zeros_like(p.bias))})
            out=root/'fit';run(data,out,manifest,split,False,'ridge',5);saved=torch.load(out/'calibration.pt',map_location='cpu',weights_only=True)
            self.assertNotEqual(saved['model']['method'],'identity');self.assertGreater(saved['summary']['validation']['scan_equal_mean']['delta_psnr_db'],2.)
            self.assertCountEqual(saved['protocol']['train_case_ids'],[p.case_id for p in tr]);self.assertCountEqual(saved['protocol']['val_case_ids'],[p.case_id for p in va])

if __name__=='__main__':unittest.main()
