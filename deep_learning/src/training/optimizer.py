"""
Optimizer and learning rate scheduler setup.
"""

import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, CosineAnnealingLR, ReduceLROnPlateau
from typing import Optional


def create_optimizer(
    model: torch.nn.Module,
    lr: float = 1e-4,
    weight_decay: float = 1e-5,
    optimizer_type: str = "adamw"
) -> torch.optim.Optimizer:
    """
    Create optimizer for model.
    
    Args:
        model: PyTorch model
        lr: Learning rate
        weight_decay: Weight decay
        optimizer_type: Type of optimizer ('adamw' or 'adam')
        
    Returns:
        Optimizer
    """
    if optimizer_type.lower() == "adamw":
        optimizer = optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
            betas=(0.9, 0.999)
        )
    elif optimizer_type.lower() == "adam":
        optimizer = optim.Adam(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
            betas=(0.9, 0.999)
        )
    else:
        raise ValueError(f"Unknown optimizer type: {optimizer_type}")
    
    return optimizer


def create_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_type: str = "cosine_warm_restarts",
    T_0: int = 10,
    T_mult: int = 2,
    eta_min: float = 1e-6,
    num_epochs: Optional[int] = None,
    mode: str = 'min',
    factor: float = 0.5,
    patience: int = 5
):
    """
    Create learning rate scheduler.
    
    Args:
        optimizer: Optimizer
        scheduler_type: Type of scheduler ('cosine_warm_restarts', 'cosine', or 'plateau')
        T_0: Number of iterations for first restart (for warm restarts)
        T_mult: Multiplication factor for T_0 after each restart
        eta_min: Minimum learning rate
        num_epochs: Number of epochs (for cosine annealing)
        mode: Mode for ReduceLROnPlateau ('min' or 'max')
        factor: Factor by which LR is reduced for ReduceLROnPlateau
        patience: Patience for ReduceLROnPlateau
        
    Returns:
        Scheduler
    """
    if scheduler_type == "cosine_warm_restarts":
        scheduler = CosineAnnealingWarmRestarts(
            optimizer,
            T_0=T_0,
            T_mult=T_mult,
            eta_min=eta_min
        )
    elif scheduler_type == "cosine":
        if num_epochs is None:
            raise ValueError("num_epochs required for cosine scheduler")
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=num_epochs,
            eta_min=eta_min
        )
    elif scheduler_type == "plateau":
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode=mode,  # Use provided mode ('max' for AUC, 'min' for loss)
            factor=factor,
            patience=patience,
            min_lr=eta_min,
            verbose=True
        )
    else:
        raise ValueError(f"Unknown scheduler type: {scheduler_type}")
    
    return scheduler

