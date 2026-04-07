"""
Training loop with LR warmup, CosineAnnealingWarmRestarts, mixup augmentation,
test-time augmentation (TTA), SWA, and early stopping.
"""
import gc
import json
import logging
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.optim.swa_utils import AveragedModel, SWALR
from torch.utils.data import DataLoader

from .evaluation import compute_metrics
from .losses import FocalLoss
from .model import POAFModel, count_parameters

logger = logging.getLogger(__name__)


class EarlyStopping:
    """Patience-based early stopping on validation AUC."""

    def __init__(self, patience: int = 25, min_delta: float = 0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.best_score = -np.inf
        self.counter = 0
        self.best_epoch = 0

    def step(self, score: float, epoch: int) -> bool:
        if score > self.best_score + self.min_delta:
            self.best_score = score
            self.counter = 0
            self.best_epoch = epoch
            return False
        self.counter += 1
        return self.counter >= self.patience


def mixup_batch(
    ecg: torch.Tensor,
    age: torch.Tensor,
    sex: torch.Tensor,
    label: torch.Tensor,
    alpha: float = 0.4,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """
    Apply mixup augmentation to a batch.

    Draws lambda from Beta(alpha, alpha), shuffles batch, and linearly
    interpolates all inputs and labels.

    Returns:
        mixed_ecg, mixed_age, mixed_sex, label_a, label_b, lam
    """
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0

    index = torch.randperm(ecg.size(0), device=ecg.device)

    mixed_ecg = lam * ecg + (1 - lam) * ecg[index]
    mixed_age = lam * age + (1 - lam) * age[index]
    mixed_sex = lam * sex + (1 - lam) * sex[index]

    return mixed_ecg, mixed_age, mixed_sex, label, label[index], lam


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip: float = 1.0,
    mixup_alpha: float = 0.4,
) -> Tuple[float, float]:
    """Train for one epoch with mixup augmentation. Returns (avg_loss, accuracy)."""
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for ecg, age, sex, label in loader:
        ecg = ecg.to(device)
        age = age.to(device)
        sex = sex.to(device)
        label = label.to(device).unsqueeze(1)

        # Mixup
        mixed_ecg, mixed_age, mixed_sex, label_a, label_b, lam = mixup_batch(
            ecg, age, sex, label, alpha=mixup_alpha
        )

        optimizer.zero_grad()
        logits = model(mixed_ecg, mixed_age, mixed_sex)

        # Mixup loss: weighted combination
        loss = lam * criterion(logits, label_a) + (1 - lam) * criterion(logits, label_b)

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        total_loss += loss.item()
        # Accuracy on original (unmixed) labels for monitoring
        preds = (torch.sigmoid(logits) >= 0.5).int()
        correct += (preds == label.int()).sum().item()
        total += label.size(0)

    avg_loss = total_loss / len(loader)
    accuracy = correct / max(total, 1)
    return avg_loss, accuracy


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run validation (no augmentation). Returns (y_true, y_prob) arrays."""
    model.eval()
    all_probs, all_labels = [], []

    for ecg, age, sex, label in loader:
        ecg = ecg.to(device)
        age = age.to(device)
        sex = sex.to(device)
        logits = model(ecg, age, sex).squeeze()
        probs = torch.sigmoid(logits).cpu().numpy()
        if probs.ndim == 0:
            probs = np.array([probs.item()])
        all_probs.extend(probs.tolist())
        all_labels.extend(label.numpy().tolist())

    return np.array(all_labels), np.clip(np.array(all_probs), 0, 1)


@torch.no_grad()
def validate_tta(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    n_augments: int = 5,
    noise_std: float = 0.02,
    scale_range: Tuple[float, float] = (0.95, 1.05),
    shift_max: int = 5,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Test-time augmentation: run each sample through model n_augments times
    with stochastic augmentations, then average predictions.

    Pass 0 is clean (no augmentation), passes 1..n_augments-1 are augmented.
    """
    model.eval()

    all_pass_probs = [[] for _ in range(n_augments)]
    all_labels = []

    for aug_idx in range(n_augments):
        pass_probs = []

        for ecg, age, sex, label in loader:
            ecg = ecg.to(device)
            age = age.to(device)
            sex = sex.to(device)

            if aug_idx > 0:
                # Gaussian noise
                ecg = ecg + torch.randn_like(ecg) * noise_std
                # Per-sample amplitude scaling
                scale = torch.empty(ecg.size(0), 1, 1, device=device).uniform_(
                    scale_range[0], scale_range[1]
                )
                ecg = ecg * scale
                # Temporal shift (circular)
                if shift_max > 0:
                    shift = torch.randint(-shift_max, shift_max + 1, (1,)).item()
                    if shift != 0:
                        ecg = torch.roll(ecg, shifts=shift, dims=2)

            logits = model(ecg, age, sex).squeeze()
            probs = torch.sigmoid(logits).cpu().numpy()
            if probs.ndim == 0:
                probs = np.array([probs.item()])
            pass_probs.extend(probs.tolist())

            if aug_idx == 0:
                all_labels.extend(label.numpy().tolist())

        all_pass_probs[aug_idx] = pass_probs

    # Average across augmentation passes
    probs_matrix = np.array(all_pass_probs)  # (n_augments, n_samples)
    y_prob = np.mean(probs_matrix, axis=0)
    y_true = np.array(all_labels)

    return y_true, np.clip(y_prob, 0, 1)


@torch.no_grad()
def _update_swa_bn(swa_model: nn.Module, loader: DataLoader, device: torch.device):
    """Reset and recompute BatchNorm stats for an SWA model with multi-input forward."""
    # Reset BN running stats
    for module in swa_model.modules():
        if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
            module.reset_running_stats()
            module.momentum = None  # use cumulative moving average

    swa_model.train()
    for ecg, age, sex, _label in loader:
        swa_model(ecg.to(device), age.to(device), sex.to(device))


def train_fold(
    fold_idx: int,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg,
    device: torch.device,
    output_dir: Path,
) -> Dict:
    """
    Train one fold: LR warmup + CosineAnnealingWarmRestarts + mixup + SWA + TTA.
    Best model by val AUC, then SWA refinement.

    Returns dict with fold metrics and predictions.
    """
    fold_dir = output_dir / f"fold_{fold_idx}"
    fold_dir.mkdir(parents=True, exist_ok=True)

    tcfg = cfg.training
    mcfg = cfg.model

    # Build model
    model = POAFModel(
        stem_channels=mcfg.stem_channels,
        block_channels=mcfg.block_channels,
        kernel_sizes=mcfg.kernel_sizes,
        n_blocks_per_stage=mcfg.n_blocks_per_stage,
        dropout=mcfg.dropout,
        n_attention_heads=mcfg.n_attention_heads,
        attention_dropout=mcfg.attention_dropout,
        age_dim=mcfg.age_dim,
        sex_dim=mcfg.sex_dim,
        fusion_hidden=mcfg.fusion_hidden,
        fusion_dropout=mcfg.fusion_dropout,
    ).to(device)

    n_params = count_parameters(model)
    logger.info(f"Fold {fold_idx}: {n_params:,} trainable parameters")

    # pos_weight=1.0 because WeightedRandomSampler in create_dataloader() already
    # balances classes in the training stream. Applying pos_weight on top would
    # double-compensate for class imbalance.
    pos_weight = 1.0

    focal_gamma = getattr(tcfg, 'focal_gamma', 1.0)
    criterion = FocalLoss(gamma=focal_gamma, pos_weight=pos_weight)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=tcfg.lr, weight_decay=tcfg.weight_decay
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=tcfg.cosine_T0, T_mult=tcfg.cosine_Tmult, eta_min=tcfg.min_lr
    )

    warmup_epochs = getattr(tcfg, 'warmup_epochs', 5)

    early_stop = EarlyStopping(patience=tcfg.patience)
    best_auc = 0.0

    for epoch in range(tcfg.epochs):
        # Train with mixup
        loss, acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            tcfg.grad_clip_norm, mixup_alpha=tcfg.mixup_alpha,
        )

        # Validate (clean, no TTA during training)
        y_true, y_prob = validate(model, val_loader, device)
        val_auc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else 0.5

        # LR schedule: linear warmup then cosine annealing
        if epoch < warmup_epochs:
            warmup_lr = tcfg.min_lr + (tcfg.lr - tcfg.min_lr) * (epoch + 1) / warmup_epochs
            for pg in optimizer.param_groups:
                pg['lr'] = warmup_lr
        else:
            scheduler.step(epoch + 1 - warmup_epochs)

        lr = optimizer.param_groups[0]["lr"]
        if (epoch + 1) % 5 == 0 or epoch == 0:
            logger.info(
                f"  E{epoch+1:03d}/{tcfg.epochs} loss={loss:.4f} acc={acc:.3f} "
                f"val_AUC={val_auc:.4f} lr={lr:.2e}"
            )

        if val_auc > best_auc:
            best_auc = val_auc
            torch.save(model.state_dict(), fold_dir / "best.pt")

        if early_stop.step(val_auc, epoch):
            logger.info(f"  Early stopping at epoch {epoch + 1}")
            break

    # ── SWA phase ──────────────────────────────────────────────────────
    swa_epochs = getattr(tcfg, 'swa_epochs', 15)
    swa_lr = getattr(tcfg, 'swa_lr', 1e-5)

    # Reload best model as starting point for SWA
    model.load_state_dict(
        torch.load(fold_dir / "best.pt", map_location=device, weights_only=True)
    )

    swa_model = AveragedModel(model)
    swa_optimizer = torch.optim.AdamW(
        model.parameters(), lr=swa_lr, weight_decay=tcfg.weight_decay
    )
    swa_scheduler = SWALR(swa_optimizer, swa_lr=swa_lr)

    logger.info(f"  Fold {fold_idx}: SWA phase ({swa_epochs} epochs, lr={swa_lr:.1e})")
    for _ in range(swa_epochs):
        train_one_epoch(
            model, train_loader, criterion, swa_optimizer, device,
            tcfg.grad_clip_norm, mixup_alpha=tcfg.mixup_alpha,
        )
        swa_model.update_parameters(model)
        swa_scheduler.step()

    # Update BatchNorm statistics for the averaged model
    _update_swa_bn(swa_model, train_loader, device)

    # ── Final evaluation ───────────────────────────────────────────────
    # Evaluate best (pre-SWA) model
    model.load_state_dict(
        torch.load(fold_dir / "best.pt", map_location=device, weights_only=True)
    )

    # Clean validation — best model
    y_true, y_prob_clean = validate(model, val_loader, device)
    auc_clean = roc_auc_score(y_true, y_prob_clean) if len(np.unique(y_true)) > 1 else 0.5

    # Clean validation — SWA model
    y_true_swa, y_prob_swa = validate(swa_model, val_loader, device)
    auc_swa = roc_auc_score(y_true_swa, y_prob_swa) if len(np.unique(y_true_swa)) > 1 else 0.5

    logger.info(f"  Fold {fold_idx} — Clean AUC={auc_clean:.4f}, SWA AUC={auc_swa:.4f}")

    # TTA validation on whichever base model is better
    if auc_swa > auc_clean:
        tta_model = swa_model
        best_base_auc = auc_swa
    else:
        tta_model = model
        best_base_auc = auc_clean

    y_true, y_prob_tta = validate_tta(
        tta_model, val_loader, device,
        n_augments=cfg.augment.tta_n_augments,
        noise_std=cfg.augment.tta_noise_std,
        scale_range=cfg.augment.tta_scale_range,
        shift_max=cfg.augment.tta_shift_max,
    )
    auc_tta = roc_auc_score(y_true, y_prob_tta) if len(np.unique(y_true)) > 1 else 0.5

    # Pick best overall
    if auc_tta >= best_base_auc:
        y_prob_final = y_prob_tta
        method = "tta" if auc_swa <= auc_clean else "swa_tta"
    elif auc_swa > auc_clean:
        y_prob_final = y_prob_swa
        method = "swa"
    else:
        y_prob_final = y_prob_clean
        method = "best_single"

    logger.info(f"  Fold {fold_idx} — TTA AUC={auc_tta:.4f}, selected method={method}")

    metrics = compute_metrics(y_true, y_prob_final, bootstrap_ci=False)
    metrics["fold"] = fold_idx
    metrics["method"] = method
    metrics["auc_clean"] = float(auc_clean)
    metrics["auc_swa"] = float(auc_swa)
    metrics["auc_tta"] = float(auc_tta)

    logger.info(
        f"  Fold {fold_idx} FINAL ({method}): AUC={metrics['auc']:.4f} "
        f"AUPRC={metrics['auprc']:.4f} Sens={metrics['sensitivity']:.3f} "
        f"Spec={metrics['specificity']:.3f}"
    )

    with open(fold_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # Clean up
    del model, swa_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        **metrics,
        "y_true": y_true.tolist(),
        "y_prob": y_prob_final.tolist(),
    }
