"""Strict, serializable experiment configuration."""
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
import math
import json

import yaml


@dataclass
class ModelConfig:
    k: int = 12
    channels: tuple[int, ...] = (8, 16, 32, 64, 96, 128)
    profile: str = "paper_core"


@dataclass
class MotionConfig:
    integration_steps: int = 7
    chunk_size: int | None = None


@dataclass
class LossConfig:
    intensity_scale: float = 1.0
    roi_weight: float = 0.01
    smoothness_weight: float = 0.001
    require_roi: bool = True


@dataclass
class DataConfig:
    manifest: str = "data/synthetic/manifest.jsonl"
    train_split: str = "train"
    val_split: str = "val"
    shape: tuple[int, int, int] = (16, 32, 32)
    num_workers: int = 0
    synthetic_motion: str = "2d"


@dataclass
class TrainingConfig:
    stage: int = 1
    epochs: int = 30
    batch_size: int = 1
    seed: int = 42
    lr_start: float = 1e-4
    lr_end: float = 1e-5
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    weight_decay: float = 0.0
    max_steps: int | None = None
    checkpoint_every: int = 50


@dataclass
class RuntimeConfig:
    device: str = "cpu"
    threads: int = 2
    deterministic: bool = True


@dataclass
class OutputConfig:
    run_dir: str = "outputs/train"


@dataclass
class ExperimentConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    motion: MotionConfig = field(default_factory=MotionConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    def validate(self):
        self.model.channels = tuple(self.model.channels)
        self.data.shape = tuple(self.data.shape)
        self.training.betas = tuple(self.training.betas)
        if self.model.k < 1 or not self.model.channels or any(c < 1 for c in self.model.channels):
            raise ValueError("model k/channels must be positive")
        if self.model.profile not in {"paper_core", "debug"}:
            raise ValueError("only paper_core/debug profiles are implemented")
        if self.model.profile == "paper_core" and len(self.model.channels) != 6:
            raise ValueError("paper_core requires six scales")
        if self.training.stage not in (1, 2) or self.training.batch_size != 1:
            raise ValueError("stage must be 1/2 and batch_size must be 1")
        if self.training.epochs < 1 or self.runtime.threads < 1 or self.data.num_workers != 0:
            raise ValueError("epochs/threads must be positive; num_workers must be 0")
        if len(self.data.shape) != 3 or any(n < 1 for n in self.data.shape):
            raise ValueError("shape must have three positive ZYX sizes")
        splits = (self.data.train_split, self.data.val_split)
        if any(not isinstance(s, str) or not s.strip() for s in splits):
            raise ValueError("training/validation split names must be nonempty strings")
        if splits[0] == splits[1] or any(s.strip().lower() == 'test' for s in splits):
            raise ValueError("training/validation splits must differ and cannot select the held-out test split")
        for n in (self.loss.intensity_scale, self.training.lr_start, self.training.lr_end, self.training.eps):
            if not math.isfinite(n) or n <= 0:
                raise ValueError("intensity_scale/learning rates/eps must be finite positive values")
        if any(not math.isfinite(n) or n < 0 for n in (self.loss.roi_weight, self.loss.smoothness_weight)):
            raise ValueError("loss weights must be finite nonnegative values")
        if not self.loss.require_roi and self.loss.roi_weight != 0:
            raise ValueError("without_coronary_roi requires roi_weight=0")
        if self.motion.integration_steps < 0 or (self.motion.chunk_size is not None and self.motion.chunk_size < 1):
            raise ValueError("invalid integration steps/chunk size")
        if self.training.max_steps is not None and self.training.max_steps < 1:
            raise ValueError("max_steps must be positive")
        if self.training.checkpoint_every < 1 or self.training.weight_decay != 0:
            raise ValueError("checkpoint_every must be positive; weight_decay is fixed at 0")
        if len(self.training.betas) != 2 or any(not 0 <= b < 1 for b in self.training.betas):
            raise ValueError("invalid Adam betas")
        return self

    def to_dict(self):
        return asdict(self)


SECTION_TYPES = {"model": ModelConfig, "motion": MotionConfig, "loss": LossConfig,
                 "data": DataConfig, "training": TrainingConfig, "runtime": RuntimeConfig,
                 "output": OutputConfig}


def config_from_dict(raw: dict) -> ExperimentConfig:
    if not isinstance(raw, dict) or set(raw) - SECTION_TYPES.keys():
        raise ValueError("unknown or invalid config sections")
    sections = {}
    for name, values in raw.items():
        if not isinstance(values, dict) or set(values) - {f.name for f in fields(SECTION_TYPES[name])}:
            raise ValueError(f"unknown or invalid config keys in {name}")
        sections[name] = SECTION_TYPES[name](**values)
    return ExperimentConfig(**sections).validate()


def load_config(path: Path) -> ExperimentConfig:
    with Path(path).open(encoding="utf-8") as stream:
        raw = json.load(stream) if Path(path).suffix.lower() == '.json' else yaml.safe_load(stream)
        return config_from_dict(raw or {})
