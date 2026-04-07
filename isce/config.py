"""
Centralized configuration for the POAF prediction pipeline.

All paths, hyperparameters, and experiment settings in one place.
Uses dataclasses for type safety and IDE autocomplete.
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple

MODULE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = MODULE_ROOT.parent
DATA_DIR = PROJECT_ROOT / "data"


@dataclass
class PathConfig:
    project_root: Path = PROJECT_ROOT
    data_dir: Path = DATA_DIR
    raw_dir: Path = DATA_DIR / "raw"
    processed_dir: Path = DATA_DIR / "processed"
    xml_dir: Path = DATA_DIR / "raw" / "ecg_xml" / "deidentified"
    cohort_csv: Path = DATA_DIR / "processed" / "cohort_all.csv"
    labels_cabg: Path = DATA_DIR / "processed" / "labels_cabg_only.csv"
    labels_valve: Path = DATA_DIR / "processed" / "labels_valve_only.csv"
    labels_all: Path = DATA_DIR / "processed" / "cohort_all.csv"
    output_dir: Path = MODULE_ROOT / "output"


@dataclass
class ECGConfig:
    n_leads: int = 12
    target_sr: int = 500
    target_samples: int = 600  # 1.2s at 500Hz — full median beat
    lead_order: List[str] = field(default_factory=lambda: [
        "I", "II", "III", "aVR", "aVL", "aVF",
        "V1", "V2", "V3", "V4", "V5", "V6",
    ])


@dataclass
class ModelConfig:
    # Multi-scale residual network
    stem_channels: int = 64
    block_channels: List[int] = field(default_factory=lambda: [64, 128, 128])
    kernel_sizes: List[int] = field(default_factory=lambda: [3, 7, 15])
    n_blocks_per_stage: int = 2
    dropout: float = 0.2
    # Temporal attention
    n_attention_heads: int = 2
    attention_dropout: float = 0.1
    # Clinical projection
    age_dim: int = 8
    sex_dim: int = 4
    # Fusion head
    fusion_hidden: int = 128
    fusion_dropout: float = 0.4


@dataclass
class TrainingConfig:
    seed: int = 42
    n_folds: int = 5
    epochs: int = 80
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 5e-3
    patience: int = 15
    grad_clip_norm: float = 1.0
    num_workers: int = 2
    # Scheduler: CosineAnnealingWarmRestarts
    cosine_T0: int = 20
    cosine_Tmult: int = 2
    min_lr: float = 1e-6
    # Label smoothing (not used by FocalLoss; kept for reference/SmoothedBCELoss)
    label_smoothing: float = 0.1
    # Mixup
    mixup_alpha: float = 0.2
    # Focal loss
    focal_gamma: float = 1.0
    # LR warmup
    warmup_epochs: int = 5
    # Stochastic Weight Averaging
    swa_epochs: int = 15
    swa_lr: float = 1e-5
    # Repeated k-fold seeds
    cv_seeds: List[int] = field(default_factory=lambda: [42, 123, 456])


@dataclass
class AugmentConfig:
    # Training augmentation
    noise_std: float = 0.03
    noise_prob: float = 0.3
    scale_range: Tuple[float, float] = (0.9, 1.1)
    scale_prob: float = 0.3
    shift_max: int = 10
    shift_prob: float = 0.2
    lead_dropout_prob: float = 0.0  # disabled — too destructive for median beats
    cutout_prob: float = 0.0  # disabled — too destructive for median beats
    cutout_max_len: int = 50
    # Test-time augmentation (milder than training)
    tta_n_augments: int = 5
    tta_noise_std: float = 0.02
    tta_scale_range: Tuple[float, float] = (0.95, 1.05)
    tta_shift_max: int = 5


@dataclass
class Config:
    paths: PathConfig = field(default_factory=PathConfig)
    ecg: ECGConfig = field(default_factory=ECGConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    augment: AugmentConfig = field(default_factory=AugmentConfig)


cfg = Config()
