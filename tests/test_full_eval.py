import pytest
import math
import numpy as np
import torch
from rstar_marvel.bridge import Grid, PullField
from rstar_marvel.prepare import Calibration
from rstar_marvel.full_eval import dynamic_phase, aggregate_case, due_epochs

class Identity(torch.nn.Module):
    def __init__(self):
        super().__init__();self.dummy=torch.nn.Parameter(torch.tensor(0.))
    def fields(self,short,spar,grid):
        return [PullField(torch.zeros(3,*grid.shape,device=short.device),grid)]*12,None


def test_full_grid_motion_tiles_cover_every_voxel_and_identity_matches_static():
    grid=Grid.diagonal((5,11,13),(1.,.5,.5))
    data=np.random.default_rng(2).uniform(.01,.04,grid.shape).astype('float32')
    short=np.broadcast_to(data/12,(12,*grid.shape)).copy()
    cal=Calibration((1.5,.001),True)
    observed,support=dynamic_phase(Identity(),data,data,short,short,grid,cal,tile=(4,8,8),overlap=(2,4,4))
    np.testing.assert_allclose(observed,cal(data),rtol=2e-6,atol=1e-7)
    assert support==1.


def test_metrics_aggregate_uses_all_valid_voxels_and_fixed_window():
    rows=[dict(mae=.01,rmse=.01,ssim=.8,valid_voxels=100,ssim_centers=50),
          dict(mae=.02,rmse=.02,ssim=.9,valid_voxels=300,ssim_centers=150)]
    got=aggregate_case(rows)
    assert math.isclose(got['mse'],(.01**2+3*.02**2)/4)
    assert math.isclose(got['rmse'],math.sqrt(got['mse']))
    assert math.isclose(got['psnr_db'],20*math.log10(.05/got['rmse']))
    assert math.isclose(got['ssim'],.875)


def test_periodic_checkpoint_queue_never_uses_non_tenth_epochs(tmp_path):
    run=tmp_path/'train/checkpoints';run.mkdir(parents=True)
    out=tmp_path/'test_metrics';out.mkdir()
    for n in (1,9,10,11,20,30): (run/f'epoch_{n:04d}.pt').touch()
    (out/'epoch_0010').mkdir();(out/'epoch_0010/metrics.json').write_text('{"complete": true, "epoch": 10}')
    assert due_epochs(run.parent,out,10)==[20,30]


def test_queued_checkpoints_share_scan_preparation_and_keep_separate_results(tmp_path,monkeypatch):
    import json
    from types import SimpleNamespace
    from rstar_marvel import full_eval, __main__ as cli
    configs=tmp_path/'configs';configs.mkdir();checkpoints=tmp_path/'train/checkpoints';checkpoints.mkdir(parents=True)
    (configs/'heart_main_gt_direct.json').write_text(json.dumps({'parent':'parent','ablation':{},'motion':{},'patch_bank':{}}))
    cases=[];rows=[]
    for i in range(13):
        name=f'case_{i:02d}';labels=list(range(1,12 if i==0 else 11))
        rows.append({'case_id':name});cases.append((SimpleNamespace(metadata={'case_id':name},row={'phase_labels':labels}),None,None))
    split={'test':rows}
    monkeypatch.setattr(full_eval,'load_parent',lambda *a,**kw:SimpleNamespace(provenance={'sha256':'parent'}))
    monkeypatch.setattr(full_eval,'load_heart_dataset',lambda *a,**kw:(split,{'test':cases}))
    monkeypatch.setattr(full_eval,'restore_motion',lambda *a,**kw:None)
    monkeypatch.setattr(cli,'_motion',lambda *a,**kw:Identity())
    for epoch in (10,20):(checkpoints/f'epoch_{epoch:04d}.pt').write_bytes(str(epoch).encode())
    monkeypatch.setattr(full_eval,'load_motion',lambda p:{'epoch':int(p.stem.split('_')[-1]),'data_split':split})
    calls=[]
    def fake(case,adapters,parent,options):
        calls.append((case.metadata['case_id'],tuple(adapters)))
        return {epoch:dict(case_id=case.metadata['case_id'],phase_labels=case.row['phase_labels'],
                           ssim=epoch/100,psnr_db=30.,mse=.001,rmse=.0316,mae=.02) for epoch in adapters}
    monkeypatch.setattr(full_eval,'evaluate_scan_batch',fake)
    full_eval.evaluate_checkpoints(tmp_path,[10,20],device='cpu')
    assert len(calls)==13 and all(epochs==(10,20) for _,epochs in calls)
    for epoch in (10,20):
        result=json.loads((tmp_path/'test_metrics'/f'epoch_{epoch:04d}'/'metrics.json').read_text())
        assert result['phase_count']==131 and result['metrics']['ssim']['mean']==pytest.approx(epoch/100)


def test_periodic_workers_claim_disjoint_epochs(tmp_path):
    from scripts.periodic_test import claim_epochs
    with claim_epochs(tmp_path,[10,20,30],2,'primary') as first:
        assert first==[10,20]
        with claim_epochs(tmp_path,[10,20,30],2,'secondary') as other:
            assert other==[30]
    with claim_epochs(tmp_path,[10,20],2,'later') as available:
        assert available==[10,20]
