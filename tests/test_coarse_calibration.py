import unittest
import tempfile
import json
from pathlib import Path
import numpy as np
import torch
from validation.coarse_calibration import CoarseProfile, coarse_psnr, fit_coarse_ridge, predict_coarse, CoarsePriorCalibration, expand_block_delta, run, load_coarse_profiles, fit_coarse_transfer, CoarseTransferGate, fit_gated_transfer


def profile(i):
    z,y,x=np.meshgrid(np.linspace(0,1,6),np.linspace(0,1,4),np.linspace(0,1,5),indexing='ij')
    host=.3*z+.1*y-.2*x; fdk=host+.03; prior=host-.02
    features=np.stack((z,y,x,host,fdk,prior,np.full_like(z,i*.1)),axis=-1).astype(np.float32)
    bias=(host-.04)*.5; n=np.full(host.shape,30.);s=n*(bias*bias+.0005)
    return CoarseProfile('case'+str(i),'group'+str(i//2),features,n,bias,s)

class CoarseCalibrationTests(unittest.TestCase):
    def test_block_expansion_and_exact_moments(self):
        e=np.arange(2*5*7*9,dtype=np.float64).reshape(2,5,7,9)*.0002-.07
        from validation.coarse_profiles import coarse_error_moments
        scale=.02;valid=np.ones_like(e,dtype=bool);valid[:,4,-1,-1]=False
        n,b,s=coarse_error_moments(e*scale,np.zeros_like(e),valid,scale,(2,4,4));delta=np.linspace(-.05,.06,n.size).reshape(n.shape)
        p=CoarseProfile('scan','group',np.zeros((*n.shape,1)),n,b,s)
        expanded=expand_block_delta(delta,(2,4,4),e.shape[1:]);actual=np.mean((e+expanded[None])[valid]**2)
        self.assertAlmostEqual(coarse_psnr(p,delta),10*np.log10(2.5**2/actual),places=10)

    def test_ridge_generalizes_known_spatial_bias(self):
        p=[profile(i) for i in range(8)];model=fit_coarse_ridge(p[:6],alpha=.01,iterations=3)
        delta=predict_coarse(model,p[7].features);self.assertEqual(delta.shape,p[7].bias.shape)
        self.assertGreater(coarse_psnr(p[7],delta)-coarse_psnr(p[7],np.zeros_like(delta)),3.)

    def test_constrained_prior_transfer_generalizes_known_low_frequency_error(self):
        names=['host_minus_prior','host_minus_fdk'];ps=[]
        rng=np.random.default_rng(12)
        for i in range(5):
            x=rng.normal(0,.1,(4,3,5,2)).astype(np.float32);bias=.4*x[...,0]+.2*x[...,1];n=np.full(bias.shape,20.);s=n*(bias*bias+.001)
            ps.append(CoarseProfile(str(i),str(i),x,n,bias,s))
        m=fit_coarse_transfer(ps[:4],names);delta=predict_coarse(m,ps[4].features)
        self.assertGreater(coarse_psnr(ps[4],delta)-coarse_psnr(ps[4],np.zeros_like(delta)),3.)
        self.assertAlmostEqual(m['static_alpha'],.4);self.assertAlmostEqual(m['temporal_alpha'],.2)
        self.assertLessEqual(m['static_alpha']+m['temporal_alpha'],1.)

    def test_gated_transfer_is_convex_and_learns_spatial_source_selection(self):
        names=['host_minus_prior','host_minus_fdk','host_prior_corr'];ps=[];rng=np.random.default_rng(2)
        for i in range(6):
            selector=rng.uniform(0,1,(4,4,5));a=rng.normal(.12,.025,selector.shape);b=-a
            x=np.stack((a,b,selector),-1).astype(np.float32);bias=np.where(selector>.5,a,b);n=np.full(bias.shape,40.);s=n*(bias*bias+.0005)
            ps.append(CoarseProfile(str(i),str(i),x,n,bias,s))
        net=CoarseTransferGate(3,(.2,.3));inp=torch.randn(1,3,3,4,5);raw=torch.randn(1,2,3,4,5);d,g=net(inp,raw)
        self.assertTrue(torch.allclose(g.sum(1),torch.ones_like(d)));self.assertTrue(bool((g>=0).all()));self.assertTrue(bool((d>=(-raw).min(1).values.clamp(max=0)-1e-6).all()));self.assertTrue(bool((d<=(-raw).max(1).values.clamp(min=0)+1e-6).all()))
        fixed=fit_coarse_transfer(ps[:4],names);m=fit_gated_transfer(ps[:4],names,epochs=100,lr=.025,width=12)
        d0=predict_coarse(fixed,ps[5].features);d1=predict_coarse(m,ps[5].features)
        self.assertGreater(coarse_psnr(ps[5],d1)-coarse_psnr(ps[5],d0),3.)

    def test_prior_network_exact_identity_initialization_and_output_gradient(self):
        names=['relative_z','relative_y','relative_x','host_mean','fdk_mean','prior_mean','phase_count'];net=CoarsePriorCalibration(names,12)
        x=torch.randn(1,len(names),7,5,6);out=net(x);self.assertEqual(tuple(out.shape),(1,7,5,6));self.assertEqual(float(out.abs().sum()),0.)
        (out-.05).square().mean().backward();self.assertGreater(float(net.head.weight.grad.abs().sum()),0.)

    def test_locked_coarse_profiles_cv_and_validation(self):
        from rstar4d.utils.io import atomic_json,sha256
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);items=[profile(i) for i in range(14)];train=items[:8];val=items[8:];manifest=root/'manifest.jsonl';split=root/'split.json';data=root/'profiles'
            manifest.write_text(''.join(json.dumps({'case_id':p.case_id,'animal_id':p.case_id,'biological_animal_id':p.group,'sha256':'src-'+p.case_id})+'\n' for p in items))
            atomic_json(split,{'train':[p.case_id for p in train],'val':[p.case_id for p in val],'test':[]});names=['relative_z','relative_y','relative_x','host_mean','fdk_mean','prior_mean','phase_count'];block=(2,3,4)
            for kind,ps in [('train',train),('val',val)]:
                folder=data/kind;(folder/'cases').mkdir(parents=True);(folder/'coarse').mkdir()
                atomic_json(folder/'protocol.json',{'split':kind,'manifest_sha256':sha256(manifest),'checkpoint_sha256':'host','tile_zyx':[16,128,128],'overlap_zyx':[8,64,64],
                            'normalization':{'scale':.02,'offset':0.},'tile_batch_size':1,'coarse_block_zyx':list(block),'case_ids':[p.case_id for p in ps]})
                for p in ps:
                    relative=Path('coarse')/(p.case_id+'.npz');file=folder/relative
                    np.savez_compressed(file,feature_names=np.array(names),features=p.features,valid_counts=p.counts,bias=p.bias,sse=p.sse,block_zyx=np.array(block),shape_zyx=np.array(p.bias.shape)*block)
                    atomic_json(folder/'cases'/f'{p.case_id}.json',{'case_id':p.case_id,'split':kind,'source_sha256':'src-'+p.case_id,'checkpoint_sha256':'host','coarse_profile':str(relative),'coarse_sha256':sha256(file),
                                'host_psnr_db':coarse_psnr(p,np.zeros_like(p.bias)),'coarse_block_bias_oracle_psnr_db':coarse_psnr(p,-p.bias)})
            # Prevalidation fit must not need or read validation artifacts.
            tr_only=root/'train_only';run([data],tr_only,manifest,split,8,'ridge',1,'cpu',train_only=True)
            train_ck=torch.load(tr_only/'calibration.pt',map_location='cpu',weights_only=True)
            self.assertEqual(train_ck['protocol']['val_count'],0);self.assertEqual(train_ck['protocol']['val_case_ids'],[]);self.assertNotIn('validation',train_ck['summary']);self.assertTrue((tr_only/'selection.json').exists())
            out=root/'fit';run([data],out,manifest,split,8,'ridge',1,'cpu');saved=torch.load(out/'calibration.pt',map_location='cpu',weights_only=True)
            self.assertNotEqual(saved['model']['method'],'identity');self.assertGreater(saved['summary']['validation']['scan_equal_mean']['delta_psnr_db'],3.)
            self.assertCountEqual(saved['protocol']['train_case_ids'],[p.case_id for p in train]);self.assertCountEqual(saved['protocol']['val_case_ids'],[p.case_id for p in val]);self.assertEqual(saved['block_zyx'],list(block))
            for fold in saved['protocol']['folds']:
                self.assertFalse(set(fold['train'])&set(fold['held_out']))
            # Corruption cannot silently enter the model fitting pipeline.
            (data/'val'/'coarse'/f'{val[0].case_id}.npz').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'hash mismatch'):load_coarse_profiles([data],manifest,split,8)

if __name__=='__main__':unittest.main()
