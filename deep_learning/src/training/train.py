"""
Training loop for POAF prediction model.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Optional, Dict, Tuple
import os
import logging
from tqdm import tqdm
import json
from datetime import datetime
import gc

try:
    from ..model.cnn_transformer import CNNTransformer
    from .optimizer import create_optimizer, create_scheduler
    from .metrics import evaluate_model, plot_roc_curve, plot_pr_curve
    from .losses import FocalLoss, WeightedFocalLoss
    from .mixup import MixUpTrainer
except ImportError:
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
    from model.cnn_transformer import CNNTransformer
    from training.optimizer import create_optimizer, create_scheduler
    from training.metrics import evaluate_model, plot_roc_curve, plot_pr_curve
    from training.losses import FocalLoss, WeightedFocalLoss
    from training.mixup import MixUpTrainer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EarlyStopping:
    """Early stopping callback with optional EMA smoothing."""
    
    def __init__(self, patience: int = 10, min_delta: float = 0.0, mode: str = 'max', use_ema: bool = False, ema_alpha: float = 0.3):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.use_ema = use_ema
        self.ema_alpha = ema_alpha
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.ema_score = None
        self.recent_scores = []  # For best-of-last-3 alternative
        
    def __call__(self, score: float) -> bool:
        # Apply EMA smoothing if enabled
        if self.use_ema:
            if self.ema_score is None:
                self.ema_score = score
            else:
                self.ema_score = self.ema_alpha * score + (1 - self.ema_alpha) * self.ema_score
            smoothed_score = self.ema_score
        else:
            smoothed_score = score
        
        # Track recent scores for best-of-last-3 alternative
        self.recent_scores.append(score)
        if len(self.recent_scores) > 3:
            self.recent_scores.pop(0)
        
        if self.best_score is None:
            self.best_score = smoothed_score
        elif self.mode == 'max':
            if smoothed_score < self.best_score + self.min_delta:
                self.counter += 1
                if self.counter >= self.patience:
                    self.early_stop = True
            else:
                self.best_score = smoothed_score
                self.counter = 0
        else:  # mode == 'min'
            if smoothed_score > self.best_score - self.min_delta:
                self.counter += 1
                if self.counter >= self.patience:
                    self.early_stop = True
            else:
                self.best_score = smoothed_score
                self.counter = 0
        
        return self.early_stop


def train_epoch(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    use_patient_level_loss: bool = False,
    patient_ids: Optional[torch.Tensor] = None,
    mixup_trainer: Optional[MixUpTrainer] = None
) -> Tuple[float, float]:
    """
    Train for one epoch.
    
    Args:
        use_patient_level_loss: If True, aggregate windows by patient before computing loss
        patient_ids: Tensor of patient IDs for each sample (required if use_patient_level_loss=True)
    
    Returns:
        Tuple of (average_loss, average_accuracy)
    """
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    
    if use_patient_level_loss:
        # Patient-level loss: group windows by patient within each batch
        # Note: This assumes dataloader batches windows from the same patient together
        # For proper patient-level batching, use a custom collate function
        for ecg, labels in tqdm(dataloader, desc="Training"):
            ecg = ecg.to(device)
            labels = labels.to(device)
            
            # Get embeddings for each window
            embeddings = model.get_embeddings(ecg)  # (B, embedding_dim)
            
            # For now, assume each batch contains windows from multiple patients
            # Group by patient ID (we'll need to pass patient IDs through dataloader)
            # For simplicity, assume each sample in batch is from a different patient
            # TODO: Implement proper patient-level batching with custom collate
            patient_embeddings = embeddings  # (B, embedding_dim) - one per window
            patient_labels = labels.unsqueeze(1)  # (B, 1)
            
            # Forward through classifier
            optimizer.zero_grad()
            logits = model.classifier(patient_embeddings)  # (B, 1)
            loss = criterion(logits, patient_labels)
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            # Metrics
            total_loss += loss.item()
            preds = (torch.sigmoid(logits) >= 0.5).int()
            total_correct += (preds == patient_labels.int()).sum().item()
            total_samples += patient_labels.size(0)
    else:
        # Window-level loss (original behavior)
        for batch in tqdm(dataloader, desc="Training"):
            # Handle different batch formats
            if len(batch) == 2:
                # Standard: (ecg, labels)
                ecg, labels = batch
                ecg = ecg.to(device)
                labels = labels.to(device).unsqueeze(1)
                pwave_features = None
                fiducial_features = None
                clinical_features = None
                comprehensive_features = None
                quality_signals = None
                age = None
                sex = None
            elif len(batch) == 3:
                # With P-wave features or clinical features: (ecg, features, labels)
                ecg, features, labels = batch
                ecg = ecg.to(device)
                labels = labels.to(device).unsqueeze(1)
                comprehensive_features = None
                quality_signals = None
                age = None
                sex = None
                
                # Check if features are P-wave features (7-dim) or clinical features (2-dim)
                if features.shape[-1] == 7:
                    pwave_features = features.to(device)
                    fiducial_features = None
                    clinical_features = None
                else:
                    pwave_features = None
                    fiducial_features = None
                    clinical_features = features.to(device)
            elif len(batch) == 4:
                # Check if FinalFusionCNN format: (ecg, age, sex, label)
                # or legacy format: (ecg, fiducial_features, clinical_features, labels)
                if hasattr(model, 'ecg_branch') and hasattr(model, 'age_proj'):
                    # FinalFusionCNN format: (ecg, age, sex, label)
                    ecg, age, sex, labels = batch
                    ecg = ecg.to(device)
                    age = age.to(device)
                    sex = sex.to(device)
                    labels = labels.to(device).unsqueeze(1)
                    pwave_features = None
                    fiducial_features = None
                    clinical_features = None
                    comprehensive_features = None
                    quality_signals = None
                else:
                    # Legacy format: (ecg, fiducial_features, clinical_features, labels)
                    ecg, fiducial_features, clinical_features, labels = batch
                    ecg = ecg.to(device)
                    fiducial_features = fiducial_features.to(device)
                    clinical_features = clinical_features.to(device) if clinical_features is not None else None
                    labels = labels.to(device).unsqueeze(1)
                    pwave_features = None
                    age = None
                    sex = None
                    comprehensive_features = None
                    quality_signals = None
            elif len(batch) == 5:
                # FinalFusionCNN with comprehensive features: (ecg, age, sex, comprehensive_features, label)
                if hasattr(model, 'ecg_branch') and hasattr(model, 'age_proj'):
                    ecg, age, sex, comprehensive_features, labels = batch
                    ecg = ecg.to(device)
                    age = age.to(device)
                    sex = sex.to(device)
                    comprehensive_features = comprehensive_features.to(device)
                    labels = labels.to(device).unsqueeze(1)
                    quality_signals = None
                    pwave_features = None
                    fiducial_features = None
                    clinical_features = None
                    
                    # Apply MixUp if enabled
                    use_mixup_this_batch = False
                    if mixup_trainer is not None and mixup_trainer.should_apply():
                        use_mixup_this_batch = True
                        mixed = mixup_trainer.apply(ecg, age=age, sex=sex, features=comprehensive_features, labels=labels)
                        ecg = mixed.ecg
                        age = mixed.age
                        comprehensive_features = mixed.features
                        # sex stays the same (categorical)
                else:
                    raise ValueError(f"Unexpected batch format: 5 elements but model doesn't support comprehensive features")
            elif len(batch) == 6:
                # FinalFusionCNN with comprehensive features + quality signals: (ecg, age, sex, comprehensive_features, quality_signals, label)
                if hasattr(model, 'ecg_branch') and hasattr(model, 'age_proj'):
                    ecg, age, sex, comprehensive_features, quality_signals, labels = batch
                    ecg = ecg.to(device)
                    age = age.to(device)
                    sex = sex.to(device)
                    comprehensive_features = comprehensive_features.to(device)
                    quality_signals = quality_signals.to(device)
                    labels = labels.to(device).unsqueeze(1)
                    pwave_features = None
                    fiducial_features = None
                    clinical_features = None
                else:
                    raise ValueError(f"Unexpected batch format: 6 elements but model doesn't support quality signals")
            else:
                raise ValueError(f"Unexpected batch size: {len(batch)}")
            
            # Forward pass
            optimizer.zero_grad()
            
            # Check if using FinalFusionCNN (age, sex format)
            if len(batch) == 6 and hasattr(model, 'ecg_branch') and hasattr(model, 'age_proj'):
                # FinalFusionCNN with comprehensive features + quality signals
                logits = model(ecg, age=age, sex=sex, comprehensive_features=comprehensive_features, quality_signals=quality_signals)
            elif len(batch) == 5 and hasattr(model, 'ecg_branch') and hasattr(model, 'age_proj'):
                # FinalFusionCNN with comprehensive features: (ecg, age, sex, comprehensive_features, label)
                logits = model(ecg, age=age, sex=sex, comprehensive_features=comprehensive_features)
                # Use MixUp loss if enabled for this batch
                if 'use_mixup_this_batch' in locals() and use_mixup_this_batch and mixup_trainer is not None:
                    loss = mixup_trainer.compute_loss(criterion, logits, mixed)
                    # Skip normal loss computation below
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    total_loss += loss.item()
                    preds = (torch.sigmoid(logits) >= 0.5).int()
                    total_correct += (preds == labels.int()).sum().item()
                    total_samples += labels.size(0)
                    del logits, loss, preds, ecg, labels, age, sex, comprehensive_features
                    if 'mixed' in locals():
                        del mixed
                    continue
            elif len(batch) == 4 and hasattr(model, 'ecg_branch') and hasattr(model, 'age_proj'):
                # FinalFusionCNN format: (ecg, age, sex, label)
                # Note: age and sex are already extracted above in batch parsing
                if 'age' not in locals() or 'sex' not in locals():
                    ecg, age, sex, labels = batch
                    ecg = ecg.to(device)
                    age = age.to(device)
                    sex = sex.to(device)
                    labels = labels.to(device).unsqueeze(1)
                logits = model(ecg, age=age, sex=sex)
            elif fiducial_features is not None:
                logits = model(ecg, engineered_features=fiducial_features, clinical_features=clinical_features)
            elif pwave_features is not None:
                logits = model(ecg, pwave_features)
            elif clinical_features is not None:
                logits = model(ecg, clinical_features=clinical_features)
            else:
                logits = model(ecg)
            loss = criterion(logits, labels)
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            # Metrics
            total_loss += loss.item()
            preds = (torch.sigmoid(logits) >= 0.5).int()
            total_correct += (preds == labels.int()).sum().item()
            total_samples += labels.size(0)
            
            # Clear intermediate tensors to save memory
            del logits, loss, preds, ecg, labels
            if 'pwave_features' in dir() and pwave_features is not None:
                del pwave_features
            if 'fiducial_features' in dir() and fiducial_features is not None:
                del fiducial_features
            if 'clinical_features' in dir() and clinical_features is not None:
                del clinical_features
            if 'comprehensive_features' in dir() and comprehensive_features is not None:
                del comprehensive_features
            if 'quality_signals' in dir() and quality_signals is not None:
                del quality_signals
            if 'age' in dir() and age is not None:
                del age
            if 'sex' in dir() and sex is not None:
                del sex
    
    avg_loss = total_loss / max(len(dataloader), 1)
    avg_acc = total_correct / max(total_samples, 1)
    
    return avg_loss, avg_acc


def train_model(
    model: nn.Module,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    num_epochs: int = 50,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    pos_weight: Optional[float] = None,
    device: Optional[torch.device] = None,
    save_dir: str = "output/models",
    early_stopping_patience: int = 10,
    scheduler_type: str = "plateau",
    T_0: int = 10,
    use_focal_loss: bool = True,
    focal_alpha: float = 0.25,
    focal_gamma: float = 1.5,
    use_patient_level_loss: bool = False,
    use_ema_early_stopping: bool = False,
    ema_alpha: float = 0.3,
    label_smoothing: float = 0.0,
    use_mixup: bool = False,
    mixup_alpha: float = 0.2,
    mixup_prob: float = 0.5
) -> Dict:
    """
    Train model with validation and early stopping.
    
    Args:
        model: PyTorch model
        train_loader: Training dataloader
        val_loader: Validation dataloader
        num_epochs: Number of epochs
        lr: Learning rate
        weight_decay: Weight decay
        pos_weight: Positive class weight for BCE loss (None = auto-calculate)
        device: Device to train on
        save_dir: Directory to save checkpoints
        early_stopping_patience: Patience for early stopping
        scheduler_type: Type of LR scheduler
        T_0: T_0 parameter for cosine warm restarts
        
    Returns:
        Dictionary with training history
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    logger.info(f"Training on device: {device}")
    
    # Move model to device
    model = model.to(device)
    
    # Calculate pos_weight if not provided
    # For patient-level loss, use reduced pos_weight (1.2-2.0) to prevent collapse
    if pos_weight is None:
        # Count positive and negative samples
        all_labels = []
        for _, labels in train_loader:
            all_labels.extend(labels.numpy())
        all_labels = np.array(all_labels)
        n_pos = all_labels.sum()
        n_neg = len(all_labels) - n_pos
        imbalance_ratio = n_neg / n_pos if n_pos > 0 else 1.0
        
        if use_patient_level_loss:
            # Patient-level loss: use conservative pos_weight (1.2-2.0)
            pos_weight_val = min(max(imbalance_ratio * 0.3, 1.2), 2.0)
            logger.info(f"Patient-level loss: Using conservative pos_weight: {pos_weight_val:.3f}")
        elif use_focal_loss:
            # Focal loss: moderate pos_weight (1.5-3.0)
            pos_weight_val = min(max(imbalance_ratio * 0.5, 1.5), 3.0)
        else:
            # BCE: For median-beat CNN, use more aggressive pos_weight to handle imbalance
            # For 5:1 imbalance, we need pos_weight ~4-5, not 2.0
            pos_weight_val = min(max(imbalance_ratio * 0.8, 2.0), 6.0)
        
        logger.info(f"Auto-calculated pos_weight: {pos_weight_val:.3f} (imbalance_ratio={imbalance_ratio:.3f}, "
                   f"pos={n_pos}, neg={n_neg})")
    else:
        pos_weight_val = pos_weight
        logger.info(f"Using provided pos_weight: {pos_weight_val:.3f}")
    
    # Loss function - use focal loss with label smoothing
    if use_focal_loss:
        # Allow higher alpha for severe imbalance (e.g., valve cohort)
        # Clamp to reasonable range (0.25-0.75) to prevent extreme values
        adjusted_alpha = max(0.25, min(0.75, focal_alpha))
        criterion = WeightedFocalLoss(
            pos_weight=pos_weight_val,
            alpha=adjusted_alpha,
            gamma=focal_gamma,
            reduction='mean',
            label_smoothing=label_smoothing
        )
        logger.info(f"Using WeightedFocalLoss (pos_weight={pos_weight_val:.3f}, alpha={adjusted_alpha:.3f}, gamma={focal_gamma}, label_smoothing={label_smoothing})")
    else:
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight_val).to(device))
        logger.info(f"Using BCEWithLogitsLoss (pos_weight={pos_weight_val:.3f})")
    
    # CPU-OPTIMIZED: Optimizer (AdamW with conservative settings)
    optimizer = create_optimizer(model, lr=lr, weight_decay=weight_decay, optimizer_type="adamw")
    
    # CPU-OPTIMIZED: Scheduler (ReduceLROnPlateau with mode="max" for AUC)
    scheduler = create_scheduler(
        optimizer,
        scheduler_type=scheduler_type,
        T_0=T_0,
        num_epochs=num_epochs,
        mode='max' if scheduler_type == "plateau" else 'min',  # Use 'max' for plateau (monitoring AUC)
        factor=0.5,  # CPU-optimized factor
        patience=5  # CPU-optimized patience
    )
    
    # Early stopping (monitor val AUC, patience 8-10 epochs)
    # Use EMA smoothing for Valve cohort to reduce variance
    early_stopping = EarlyStopping(
        patience=early_stopping_patience, 
        mode='max',
        use_ema=use_ema_early_stopping,
        ema_alpha=ema_alpha
    )
    
    # MixUp trainer for data augmentation (improves generalization + calibration)
    mixup_trainer = None
    if use_mixup:
        mixup_trainer = MixUpTrainer(alpha=mixup_alpha, prob=mixup_prob)
        logger.info(f"Using MixUp augmentation (alpha={mixup_alpha}, prob={mixup_prob})")
    
    # Training history
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': [],
        'val_auc': []
    }
    
    best_val_auc = 0.0
    os.makedirs(save_dir, exist_ok=True)
    
    for epoch in range(num_epochs):
        logger.info(f"\nEpoch {epoch + 1}/{num_epochs}")
        
        # Train
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device,
            use_patient_level_loss=use_patient_level_loss,
            mixup_trainer=mixup_trainer
        )
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        
        # Validate
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                # Handle different batch formats
                if len(batch) == 2:
                    # Standard: (ecg, labels)
                    ecg, labels = batch
                    ecg = ecg.to(device)
                    labels = labels.to(device).unsqueeze(1)
                    pwave_features = None
                    fiducial_features = None
                    clinical_features = None
                elif len(batch) == 3:
                    # With P-wave features or clinical features: (ecg, features, labels)
                    ecg, features, labels = batch
                    ecg = ecg.to(device)
                    labels = labels.to(device).unsqueeze(1)
                    if features.shape[-1] == 7:
                        pwave_features = features.to(device)
                        fiducial_features = None
                        clinical_features = None
                    else:
                        pwave_features = None
                        fiducial_features = None
                        clinical_features = features.to(device)
                elif len(batch) == 4:
                    # Check if FinalFusionCNN format or legacy format
                    if hasattr(model, 'ecg_branch') and hasattr(model, 'age_proj'):
                        # FinalFusionCNN format: (ecg, age, sex, label)
                        ecg, age, sex, labels = batch
                        ecg = ecg.to(device)
                        age = age.to(device)
                        sex = sex.to(device)
                        labels = labels.to(device).unsqueeze(1)
                        pwave_features = None
                        fiducial_features = None
                        clinical_features = None
                        comprehensive_features = None
                elif len(batch) == 5:
                    # FinalFusionCNN with comprehensive features: (ecg, age, sex, comprehensive_features, label)
                    if hasattr(model, 'ecg_branch') and hasattr(model, 'age_proj'):
                        ecg, age, sex, comprehensive_features, labels = batch
                        ecg = ecg.to(device)
                        age = age.to(device)
                        sex = sex.to(device)
                        comprehensive_features = comprehensive_features.to(device)
                        labels = labels.to(device).unsqueeze(1)
                        quality_signals = None
                        pwave_features = None
                        fiducial_features = None
                        clinical_features = None
                    else:
                        # Legacy format: (ecg, fiducial_features, clinical_features, labels)
                        ecg, fiducial_features, clinical_features, labels = batch
                        ecg = ecg.to(device)
                        fiducial_features = fiducial_features.to(device)
                        clinical_features = clinical_features.to(device) if clinical_features is not None else None
                        labels = labels.to(device).unsqueeze(1)
                        pwave_features = None
                        age = None
                        sex = None
                        quality_signals = None
                elif len(batch) == 6:
                    # FinalFusionCNN with comprehensive features + quality signals: (ecg, age, sex, comprehensive_features, quality_signals, label)
                    if hasattr(model, 'ecg_branch') and hasattr(model, 'age_proj'):
                        ecg, age, sex, comprehensive_features, quality_signals, labels = batch
                        ecg = ecg.to(device)
                        age = age.to(device)
                        sex = sex.to(device)
                        comprehensive_features = comprehensive_features.to(device)
                        quality_signals = quality_signals.to(device)
                        labels = labels.to(device).unsqueeze(1)
                        pwave_features = None
                        fiducial_features = None
                        clinical_features = None
                    else:
                        raise ValueError(f"Unexpected batch format: 6 elements but model doesn't support quality signals")
                else:
                    raise ValueError(f"Unexpected batch size: {len(batch)}")
                
                # Forward pass
                # Check if using FinalFusionCNN (age, sex format)
                if len(batch) == 6 and hasattr(model, 'ecg_branch') and hasattr(model, 'age_proj'):
                    # FinalFusionCNN with comprehensive features + quality signals
                    logits = model(ecg, age=age, sex=sex, comprehensive_features=comprehensive_features, quality_signals=quality_signals)
                elif len(batch) == 5 and hasattr(model, 'ecg_branch') and hasattr(model, 'age_proj'):
                    # FinalFusionCNN with comprehensive features
                    logits = model(ecg, age=age, sex=sex, comprehensive_features=comprehensive_features)
                elif len(batch) == 4 and hasattr(model, 'ecg_branch') and hasattr(model, 'age_proj'):
                    # FinalFusionCNN format - age and sex should be defined above
                    if 'age' in locals() and 'sex' in locals() and age is not None and sex is not None:
                        logits = model(ecg, age=age, sex=sex)
                    else:
                        # Fallback: extract again
                        ecg, age, sex, labels = batch
                        ecg = ecg.to(device)
                        age = age.to(device)
                        sex = sex.to(device)
                        labels = labels.to(device).unsqueeze(1)
                        logits = model(ecg, age=age, sex=sex)
                elif fiducial_features is not None:
                    logits = model(ecg, engineered_features=fiducial_features, clinical_features=clinical_features)
                elif pwave_features is not None:
                    logits = model(ecg, pwave_features)
                elif clinical_features is not None:
                    logits = model(ecg, clinical_features=clinical_features)
                else:
                    logits = model(ecg)
                val_loss += criterion(logits, labels).item()
        val_loss /= len(val_loader)
        
        val_metrics, _, _, _ = evaluate_model(model, val_loader, device)
        val_acc = val_metrics['accuracy']
        val_auc = val_metrics['auc_roc']
        
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['val_auc'].append(val_auc)
        
        # CPU-OPTIMIZED: Update scheduler
        if scheduler_type == "plateau":
            # ReduceLROnPlateau with mode='max' - pass AUC directly (higher is better)
            scheduler.step(val_auc)
        else:
            scheduler.step()
        
        logger.info(
            f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}, Val AUC: {val_auc:.4f}"
        )
        
        # Save best model
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_model_path = os.path.join(save_dir, "best_model.pt")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_auc': val_auc,
                'history': history
            }, best_model_path)
            logger.info(f"Saved best model with Val AUC: {val_auc:.4f}")
        
        # Early stopping
        if early_stopping(val_auc):
            logger.info(f"Early stopping triggered at epoch {epoch + 1}")
            break
        
        # Memory cleanup after each epoch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
    
    # Load best model
    checkpoint = torch.load(os.path.join(save_dir, "best_model.pt"))
    model.load_state_dict(checkpoint['model_state_dict'])
    logger.info(f"Loaded best model with Val AUC: {best_val_auc:.4f}")
    
    # Final memory cleanup
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    
    return history

