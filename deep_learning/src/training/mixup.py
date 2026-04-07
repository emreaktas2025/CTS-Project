"""
MixUp and CutMix augmentation for ECG data.

MixUp is particularly effective for imbalanced medical data as it:
1. Creates synthetic interpolated samples in feature space
2. Acts as strong regularization (prevents overfitting)
3. Improves calibration of predicted probabilities

Reference: mixup: Beyond Empirical Risk Minimization (ICLR 2018)
"""

import torch
import numpy as np
from typing import Tuple, Optional


def mixup_data(
    x: torch.Tensor,
    y: torch.Tensor,
    alpha: float = 0.2,
    use_cuda: bool = False
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """
    Apply MixUp to a batch of data.
    
    Args:
        x: Input tensor (batch_size, ...)
        y: Label tensor (batch_size, 1) - must be float for soft labels
        alpha: MixUp interpolation parameter (0 = no mixup, higher = more mixing)
        use_cuda: Whether to use CUDA
        
    Returns:
        mixed_x: Mixed inputs
        y_a: Original labels
        y_b: Shuffled labels
        lam: Mixing coefficient
    """
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0
    
    batch_size = x.size(0)
    
    if use_cuda:
        index = torch.randperm(batch_size).cuda()
    else:
        index = torch.randperm(batch_size)
    
    # Mix inputs
    mixed_x = lam * x + (1 - lam) * x[index, :]
    
    # Get both sets of labels for mixed loss
    y_a, y_b = y, y[index]
    
    return mixed_x, y_a, y_b, lam


def mixup_criterion(
    criterion: torch.nn.Module,
    pred: torch.Tensor,
    y_a: torch.Tensor,
    y_b: torch.Tensor,
    lam: float
) -> torch.Tensor:
    """
    Compute mixed loss for MixUp.
    
    Args:
        criterion: Loss function
        pred: Model predictions (logits)
        y_a: Original labels
        y_b: Shuffled labels
        lam: Mixing coefficient
        
    Returns:
        Mixed loss value
    """
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


def mixup_batch_with_features(
    ecg: torch.Tensor,
    age: Optional[torch.Tensor],
    sex: Optional[torch.Tensor],
    features: Optional[torch.Tensor],
    labels: torch.Tensor,
    alpha: float = 0.2
) -> Tuple[torch.Tensor, ...]:
    """
    Apply MixUp to a batch with multiple input modalities.
    
    Args:
        ecg: ECG tensor (batch, 12, length)
        age: Age tensor (batch, 1)
        sex: Sex tensor (batch, 1)
        features: Comprehensive features (batch, n_features)
        labels: Labels (batch, 1)
        alpha: MixUp alpha parameter
        
    Returns:
        Tuple of mixed tensors and mixing info (mixed_ecg, mixed_age, mixed_sex, 
        mixed_features, labels_a, labels_b, lam)
    """
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0
    
    batch_size = ecg.size(0)
    index = torch.randperm(batch_size)
    
    # Mix ECG (main input)
    mixed_ecg = lam * ecg + (1 - lam) * ecg[index]
    
    # Mix other tensors if provided
    mixed_age = None
    if age is not None:
        mixed_age = lam * age + (1 - lam) * age[index]
    
    mixed_sex = None
    if sex is not None:
        # For categorical (sex), keep original (could also use soft assignment)
        mixed_sex = sex  # Keep original, will use weighted loss
    
    mixed_features = None
    if features is not None:
        mixed_features = lam * features + (1 - lam) * features[index]
    
    # Labels for weighted loss
    labels_a = labels
    labels_b = labels[index]
    
    return mixed_ecg, mixed_age, mixed_sex, mixed_features, labels_a, labels_b, lam


class MixUpTrainer:
    """
    Helper class for MixUp training.
    
    Usage:
        mixup = MixUpTrainer(alpha=0.2, prob=0.5)
        
        for ecg, age, sex, features, labels in dataloader:
            if mixup.should_apply():
                mixed = mixup.apply(ecg, age, sex, features, labels)
                logits = model(mixed.ecg, age=mixed.age, ...)
                loss = mixup.compute_loss(criterion, logits, mixed)
            else:
                logits = model(ecg, age=age, ...)
                loss = criterion(logits, labels)
    """
    
    def __init__(self, alpha: float = 0.2, prob: float = 0.5):
        """
        Args:
            alpha: MixUp interpolation parameter
            prob: Probability of applying MixUp to a batch
        """
        self.alpha = alpha
        self.prob = prob
        self._lam = 1.0
        self._labels_a = None
        self._labels_b = None
    
    def should_apply(self) -> bool:
        """Return True if MixUp should be applied to this batch."""
        return np.random.rand() < self.prob
    
    def apply(
        self,
        ecg: torch.Tensor,
        age: Optional[torch.Tensor] = None,
        sex: Optional[torch.Tensor] = None,
        features: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None
    ) -> 'MixedBatch':
        """Apply MixUp to batch and return mixed data."""
        if self.alpha > 0:
            self._lam = np.random.beta(self.alpha, self.alpha)
        else:
            self._lam = 1.0
        
        batch_size = ecg.size(0)
        device = ecg.device
        index = torch.randperm(batch_size, device=device)
        
        result = MixedBatch()
        result.ecg = self._lam * ecg + (1 - self._lam) * ecg[index]
        result.age = self._lam * age + (1 - self._lam) * age[index] if age is not None else None
        result.sex = sex  # Keep original for categorical
        result.features = self._lam * features + (1 - self._lam) * features[index] if features is not None else None
        result.quality = None  # Quality signals not mixed
        
        if labels is not None:
            self._labels_a = labels
            self._labels_b = labels[index]
            result.labels_a = self._labels_a
            result.labels_b = self._labels_b
        
        result.lam = self._lam
        return result
    
    def compute_loss(
        self,
        criterion: torch.nn.Module,
        pred: torch.Tensor,
        mixed: 'MixedBatch'
    ) -> torch.Tensor:
        """Compute MixUp-weighted loss."""
        return mixed.lam * criterion(pred, mixed.labels_a) + \
               (1 - mixed.lam) * criterion(pred, mixed.labels_b)


class MixedBatch:
    """Container for mixed batch data."""
    
    def __init__(self):
        self.ecg = None
        self.age = None
        self.sex = None
        self.features = None
        self.quality = None
        self.labels_a = None
        self.labels_b = None
        self.lam = 1.0

