import torch
from ..config import TrainingConfig
from ..models.mpnet import MPNet


def initialize_stage2(model: MPNet, stage1_state: dict) -> dict:
    model.load_state_dict(stage1_state, strict=True)
    model.configure_stage(2, zero_z=True)
    return {'copied': list(stage1_state), 'zeroed': [n for n in stage1_state if '.z.' in n] + ['head.weight[2::3]', 'head.bias[2::3]']}


def build_optimizer(model: MPNet, config: TrainingConfig) -> torch.optim.Adam:
    return torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=config.lr_start,
                            betas=config.betas, eps=config.eps, weight_decay=config.weight_decay)
