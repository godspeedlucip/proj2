import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch
import yaml


def test_help_and_bad_arguments():
    for module in ('train', 'infer', 'make_synthetic'):
        result = subprocess.run([sys.executable, '-m', f'marvel.{module}', '--help'], capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
    result = subprocess.run([sys.executable, '-m', 'marvel.train', '--init-stage1', 'a', '--resume', 'b'], capture_output=True)
    assert result.returncode != 0


def test_train_infer_unlabelled_cache(tmp_path):
    from marvel.config import ExperimentConfig, ModelConfig
    from marvel.data.synthetic import make_synthetic_dataset
    from marvel.train import main as train
    from marvel.infer import main as infer
    manifest = make_synthetic_dataset(tmp_path/'data', k=4, shape=(8, 12, 12), motion='2d')
    cfg = ExperimentConfig(model=ModelConfig(k=4, channels=(2, 4), profile='debug'))
    cfg.data.manifest = str(manifest); cfg.training.epochs = 1; cfg.output.run_dir = str(tmp_path/'run')
    p = tmp_path/'c.yaml'; p.write_text(yaml.safe_dump(cfg.to_dict()))
    assert train(['--config', str(p)]) == 0
    row = json.loads(manifest.read_text().splitlines()[0])
    original = manifest.parent/row['array_path']
    with np.load(original) as data: arrays = {n:data[n] for n in data.files if n not in ('target', 'coronary_mask')}
    np.savez_compressed(tmp_path/'unlabelled.npz', **arrays)
    row['array_path'] = 'unlabelled.npz'
    unknown = tmp_path/'inference.jsonl'; unknown.write_text(json.dumps(row)+'\n')
    assert infer(['--config', str(p), '--checkpoint', str(tmp_path/'run'/'best.pt'), '--manifest', str(unknown), '--output-dir', str(tmp_path/'out')]) == 0
    meta = json.loads((tmp_path/'out'/'0000.json').read_text())
    assert meta['sample']['sample_id'] == row['sample_id']
    assert meta['metrics'] == {} and meta['displacement_unit'] == 'voxel'
    assert not list((tmp_path/'out').glob('*.nii.gz'))
    with np.load(tmp_path/'out'/'0000.npz') as data: assert data['prediction'].shape == (1, 8, 12, 12)


def test_nifti_export_world_coordinates(tmp_path):
    import nibabel as nib
    from marvel.contracts import Batch, SampleMeta
    from marvel.infer import export_prediction
    image = torch.arange(2*3*4).reshape(1, 1, 2, 3, 4).float()
    d = torch.zeros(1, 1, 3, 2, 3, 4); d[:, :, 0] = 1
    affine = np.diag([2., 3., 4., 1.])
    meta = SampleMeta('export', 'one', k=1, spatial_unit='mm', affine=affine.tolist(), spacing_xyz=[2, 3, 4])
    batch = Batch(image, image, None, None, None, [meta])
    export_prediction({'prediction':image, 'velocity':d, 'displacement':d}, batch, tmp_path/'case')
    n = nib.load(tmp_path/'case_prediction.nii.gz')
    assert n.shape == (4, 3, 2) and np.array_equal(n.affine, affine)
    v = nib.load(tmp_path/'case_displacement_world_mm.nii.gz').get_fdata()
    assert v.shape == (4, 3, 2, 1, 3)
    assert np.all(v[..., 0] == 2) and np.all(v[..., 1:] == 0)
