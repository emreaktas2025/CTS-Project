"""
Loss functions for POAF prediction.

FocalLoss: down-weights easy examples via (1-pt)^gamma, focusing on hard cases.
SmoothedBCELoss: BCE with label smoothing and pos_weight (kept for reference).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SmoothedBCELoss(nn.Module):
    """
    Binary cross-entropy with label smoothing and pos_weight.

    Smoothing: targets 0 -> ls/2, targets 1 -> 1 - ls/2.
    With label_smoothing=0.04: 0 -> 0.02, 1 -> 0.98.
    """

    def __init__(self, pos_weight: float = 1.0, label_smoothing: float = 0.04):
        super().__init__()
        self.pos_weight = pos_weight
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if self.label_smoothing > 0:
            targets = targets * (1 - self.label_smoothing) + 0.5 * self.label_smoothing

        pw = torch.tensor(self.pos_weight, device=logits.device, dtype=logits.dtype)
        return F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pw)


class FocalLoss(nn.Module):
    """
    Focal loss for binary classification: -(1-pt)^gamma * log(pt).

    Down-weights easy (well-classified) examples so the model focuses on
    hard cases near the decision boundary.

    Args:
        gamma: focusing parameter. gamma=0 recovers BCE. Default 2.0.
        pos_weight: weight for positive class. Default 1.0.
    """

    def __init__(self, gamma: float = 2.0, pos_weight: float = 1.0):
        super().__init__()
        self.gamma = gamma
        self.pos_weight = pos_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        pt = torch.where(targets >= 0.5, probs, 1 - probs)
        focal_weight = (1 - pt) ** self.gamma
        pw = torch.tensor(self.pos_weight, device=logits.device, dtype=logits.dtype)
        bce = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pw, reduction='none')
        return (focal_weight * bce).mean()
