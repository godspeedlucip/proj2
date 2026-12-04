from copy import deepcopy
from pathlib import Path
import hashlib
import random

import numpy as np
import torch


def source_digest():
    root = Path(__file__).resolve().parents[1]
    sha = hashlib.sha256()
    for path in sorted(root.rglob('*.py')):
        sha.update(str(path.relative_to(root)).encode()); sha.update(path.read_bytes())
    return sha.hexdigest()


def atomic_save(payload, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+'.tmp')
    torch.save(payload, temp)
    temp.replace(path)


def compatible_config(raw):
    result = deepcopy(raw)
    result.pop('output', None)
    for name in ('max_steps', 'checkpoint_every'): result['training'].pop(name, None)
    for name in ('device', 'threads'): result['runtime'].pop(name, None)
    return result


def save_checkpoint(path: Path, *, trainer) -> None:
    ns = np.random.get_state()
    payload = {'format_version': 1, 'kind': 'training', 'model': trainer.pipeline.model.state_dict(),
               'optimizer': trainer.optimizer.state_dict(), 'config': trainer.config.to_dict(),
               'epoch': trainer.epoch, 'cursor': trainer.cursor, 'global_step': trainer.global_step,
               'best_val_loss': trainer.best_val_loss, 'best_model': trainer.best_model,
               'data_fingerprints': trainer.data_fingerprints, 'source_sha256': source_digest(),
               'rng': {'python': random.getstate(), 'numpy': (ns[0], ns[1].tolist(), ns[2], ns[3], ns[4]),
                       'torch': torch.get_rng_state(),
                       'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}}
    atomic_save(payload, path)


def restore_checkpoint(path: Path, *, trainer) -> None:
    p = torch.load(path, map_location='cpu', weights_only=True)
    if p.get('format_version') != 1 or p.get('kind') != 'training':
        raise ValueError('resume requires a full training checkpoint (last.pt), not best weights')
    if compatible_config(p['config']) != compatible_config(trainer.config.to_dict()):
        raise ValueError('incompatible resume config')
    if p['data_fingerprints'] != trainer.data_fingerprints: raise ValueError('resume data fingerprint mismatch')
    trainer.pipeline.model.load_state_dict(p['model'], strict=True)
    trainer.optimizer.load_state_dict(p['optimizer'])
    for state in trainer.optimizer.state.values():
        for key, value in state.items():
            if isinstance(value, torch.Tensor) and key != 'step': state[key] = value.to(trainer.device)
    for key in ('epoch', 'cursor', 'global_step', 'best_val_loss', 'best_model'):
        setattr(trainer, key, p[key])
    random.setstate(p['rng']['python'])
    ns = p['rng']['numpy']; np.random.set_state((ns[0], np.asarray(ns[1], dtype=np.uint32), *ns[2:]))
    torch.set_rng_state(p['rng']['torch'])
    if trainer.device.type == 'cuda' and p['rng']['cuda']:
        if len(p['rng']['cuda']) == torch.cuda.device_count(): torch.cuda.set_rng_state_all(p['rng']['cuda'])
    trainer.resume_info = {'source_checkpoint': str(Path(path).resolve()), 'original_device': p['config']['runtime']['device'],
                           'source_changed': p['source_sha256'] != source_digest()}
