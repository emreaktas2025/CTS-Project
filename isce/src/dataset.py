"""
PyTorch Dataset and DataLoader utilities for POAF prediction.

Returns (ecg, age, sex, label) tensors — no extracted XML features.
"""
import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from .preprocessing import augment_ecg, z_score_normalize
from .xml_parser import load_median_beat

logger = logging.getLogger(__name__)


class POAFDataset(Dataset):
    """
    Dataset for POAF prediction: ECG median beat + age + sex.

    Each sample returns:
        ecg:   (12, target_samples) float32, z-normalized
        age:   (1,) float32, z-scored using train set statistics
        sex:   (1,) float32, centered (-0.5 male, +0.5 female)
        label: float32 scalar (0 or 1)
    """

    def __init__(
        self,
        xml_paths: List[str],
        labels: List[int],
        clinical: List[Dict],
        target_samples: int = 600,
        target_sr: int = 500,
        augment: bool = False,
        augment_params: Optional[Dict] = None,
        age_mean: float = 65.0,
        age_std: float = 10.0,
    ):
        self.xml_paths = xml_paths
        self.labels = np.array(labels, dtype=np.float32)
        self.clinical = clinical
        self.target_samples = target_samples
        self.target_sr = target_sr
        self.augment = augment
        self.aug_params = augment_params or {}
        self.age_mean = age_mean
        self.age_std = max(age_std, 1.0)

    def __len__(self) -> int:
        return len(self.xml_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, ...]:
        # Load ECG
        ecg = load_median_beat(self.xml_paths[idx], self.target_samples, self.target_sr)
        ecg = z_score_normalize(ecg)

        if self.augment:
            ecg = augment_ecg(ecg, **self.aug_params)

        # Clinical features
        clin = self.clinical[idx] if idx < len(self.clinical) else {}
        age_val = clin.get("age_at_surgery")
        sex_val = clin.get("gender")

        # Z-score age (train-set statistics)
        if pd.notna(age_val) and age_val is not None and age_val > 0:
            age = (float(age_val) - self.age_mean) / self.age_std
        else:
            age = 0.0  # Population mean after z-scoring

        # Center sex: 0 (male/0.0) → -0.5, 1 (female/1.0) → +0.5
        if pd.notna(sex_val) and sex_val is not None:
            sex = float(sex_val) - 0.5
        else:
            sex = 0.0  # Midpoint

        return (
            torch.from_numpy(ecg).float(),
            torch.tensor([age], dtype=torch.float32),
            torch.tensor([sex], dtype=torch.float32),
            torch.tensor(self.labels[idx], dtype=torch.float32),
        )


def compute_age_stats(clinical: List[Dict]) -> Tuple[float, float]:
    """Compute age mean and std from a list of clinical records."""
    ages = []
    for c in clinical:
        a = c.get("age_at_surgery")
        if pd.notna(a) and a is not None and a > 0:
            ages.append(float(a))
    if not ages:
        return 65.0, 10.0
    return float(np.mean(ages)), float(np.std(ages)) if len(ages) > 1 else 10.0


def create_dataloader(
    dataset: POAFDataset,
    batch_size: int,
    is_train: bool,
    num_workers: int = 2,
) -> DataLoader:
    """
    Create DataLoader with WeightedRandomSampler for training (class balance).
    """
    if is_train:
        labels = dataset.labels.astype(np.int64)
        class_counts = np.bincount(labels)
        weights = (1.0 / class_counts)[labels].astype(np.float32)
        sampler = WeightedRandomSampler(weights, len(weights), replacement=True)
        return DataLoader(
            dataset, batch_size=batch_size, sampler=sampler,
            num_workers=num_workers, pin_memory=True, drop_last=True,
        )
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
