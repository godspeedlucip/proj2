import argparse
from dataclasses import asdict
from pathlib import Path
import json

import nibabel as nib
import numpy as np
import torch

from .config import load_config, config_from_dict
from .data.cached import CachedDataset, collate_samples, slice_batch
from .models.mpnet import MPNet
from .pipeline import MarvelPipeline
from .motion.geometry import voxel_to_world_vectors
from .evaluation.diagnostics import image_metrics


def export_prediction(output: dict, batch, prefix: Path):
    prefix = Path(prefix); prefix.parent.mkdir(parents=True, exist_ok=True)
    if len(batch.meta) != 1: raise ValueError('export expects one sample')
    arrays = {k: v[0].detach().cpu().numpy() for k, v in output.items()}
    np.savez_compressed(prefix.with_suffix('.npz'), **arrays)
    meta = batch.meta[0]
    payload = {'sample': asdict(meta), 'array_axes': {'prediction': 'CZYX', 'velocity': 'K3ZYX', 'displacement': 'K3ZYX'},
               'components': ['dx', 'dy', 'dz'], 'displacement_unit': 'voxel', 'direction': 'target_to_source_pull',
               'metrics': image_metrics(output['prediction'], batch), 'nifti_world_export': False}
    if meta.spatial_unit == 'mm' and meta.affine is not None:
        affine = np.asarray(meta.affine, dtype=np.float64)
        world = voxel_to_world_vectors(output['displacement'][0], torch.as_tensor(affine, device=output['displacement'].device))
        volume = arrays['prediction'][0].transpose(2, 1, 0)
        n = nib.Nifti1Image(volume, affine); n.header.set_xyzt_units('mm')
        nib.save(n, str(prefix)+'_prediction.nii.gz')
        vec = world.detach().cpu().numpy().transpose(4, 3, 2, 0, 1)
        n = nib.Nifti1Image(vec, affine); n.header.set_xyzt_units('mm'); n.header.set_intent('vector')
        nib.save(n, str(prefix)+'_displacement_world_mm.nii.gz')
        payload['nifti_world_export'] = True
    prefix.with_suffix('.json').write_text(json.dumps(payload, indent=2, allow_nan=False), encoding='utf-8')


@torch.no_grad()
def main(argv=None):
    p = argparse.ArgumentParser(description='Reconstruct from cached PAR; target labels are optional.')
    p.add_argument('--config', type=Path, required=True); p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True); p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--device')
    args = p.parse_args(argv)
    try:
        config = load_config(args.config)
        ck = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
        saved = config_from_dict(ck['config'])
        if ck.get('format_version') != 1 or saved.model != config.model or saved.loss != config.loss or saved.motion != config.motion or saved.training.stage != config.training.stage:
            raise ValueError('inference config does not match checkpoint model/stage/normalization')
        device = torch.device(args.device or config.runtime.device)
        if device.type == 'cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA requested but unavailable')
        torch.set_num_threads(config.runtime.threads)
        model = MPNet(config.model); model.configure_stage(config.training.stage); model.load_state_dict(ck['model'], strict=True)
        pipeline = MarvelPipeline(model, config.motion.integration_steps, config.loss.intensity_scale, config.motion.chunk_size).to(device).eval()
        ds = CachedDataset(args.manifest, k=config.model.k, purpose='infer', require_roi=False)
        if args.output_dir.exists() and any(args.output_dir.iterdir()): raise FileExistsError('output directory is not empty')
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for i, item in enumerate(ds):
            batch = collate_samples([item]).to(device)
            if any(m.intensity_scale is not None and m.intensity_scale != config.loss.intensity_scale for m in batch.meta):
                raise ValueError('inference intensity scale differs from sample metadata')
            if config.training.stage == 1:
                slices = [pipeline(slice_batch(batch, [z])) for z in range(batch.spar.shape[2])]
                output = {key: torch.cat([o[key] for o in slices], dim=2 if key == 'prediction' else 3) for key in slices[0]}
            else: output = pipeline(batch)
            export_prediction(output, batch, args.output_dir/f'{i:04d}')
        print(json.dumps({'samples': len(ds), 'output_dir': str(args.output_dir)}))
        return 0
    except (ValueError, OSError, RuntimeError, KeyError) as exc: p.exit(2, f'error: {exc}\n')


if __name__ == '__main__': raise SystemExit(main())
