import argparse
from dataclasses import asdict
from pathlib import Path
import json

import torch

from .config import load_config, config_from_dict
from .data.cached import CachedDataset
from .models.mpnet import MPNet
from .pipeline import MarvelPipeline
from .training.engine import Trainer, seed_everything
from .training.stages import initialize_stage2


def main(argv=None):
    parser = argparse.ArgumentParser(description='Train the MARVEL paper-core reproduction on cached SPAR.')
    parser.add_argument('--config', type=Path, required=True)
    init = parser.add_mutually_exclusive_group()
    init.add_argument('--init-stage1', type=Path)
    init.add_argument('--resume', type=Path)
    parser.add_argument('--device')
    parser.add_argument('--max-steps', type=int, help='Absolute global-step limit, including steps before resume.')
    parser.add_argument('--stage', type=int, choices=[1, 2])
    parser.add_argument('--run-dir')
    parser.add_argument('--manifest')
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        if args.device: config.runtime.device = args.device
        if args.max_steps is not None: config.training.max_steps = args.max_steps
        if args.stage is not None: config.training.stage = args.stage
        if args.run_dir: config.output.run_dir = args.run_dir
        if args.manifest: config.data.manifest = args.manifest
        config.validate(); seed_everything(config.training.seed)
        model = MPNet(config.model)
        transfer = None
        if args.init_stage1:
            ck = torch.load(args.init_stage1, map_location='cpu', weights_only=True)
            previous = config_from_dict(ck['config'])
            if ck.get('format_version') != 1 or previous.training.stage != 1 or config.training.stage != 2:
                raise ValueError('init-stage1 requires stage1 checkpoint and stage2 target')
            if previous.model != config.model or previous.loss != config.loss:
                raise ValueError('stage transition model/normalization/loss config mismatch')
            transfer = initialize_stage2(model, ck['model'])
        pipeline = MarvelPipeline(model, config.motion.integration_steps, config.loss.intensity_scale, config.motion.chunk_size)
        trainer = Trainer(config, pipeline)
        train_data = CachedDataset(Path(config.data.manifest), k=config.model.k, purpose='train', require_roi=config.loss.require_roi, split=config.data.train_split)
        val_data = CachedDataset(Path(config.data.manifest), k=config.model.k, purpose='val', require_roi=config.loss.require_roi, split=config.data.val_split)
        result = trainer.fit(train_data, val_data, resume=args.resume)
        if transfer:
            (Path(result.run_dir)/'stage_transition.json').write_text(json.dumps(transfer, indent=2), encoding='utf-8')
        print(json.dumps(asdict(result)))
        return 0
    except (ValueError, OSError, RuntimeError, KeyError) as exc: parser.exit(2, f'error: {exc}\n')


if __name__ == '__main__': raise SystemExit(main())
