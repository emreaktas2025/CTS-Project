"""
Temperature scaling for model calibration.

Temperature scaling improves predicted probability calibration,
which can significantly improve AUC when combined with threshold optimization.

Reference: On Calibration of Modern Neural Networks (ICML 2017)
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from typing import Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class TemperatureScaling(nn.Module):
    """
    Temperature scaling layer for model calibration.
    
    Usage:
        # After training, calibrate on validation set
        calibrator = TemperatureScaling()
        calibrator.fit(model, val_loader, device)
        
        # During inference
        logits = model(x)
        calibrated_probs = calibrator(logits)
    """
    
    def __init__(self):
        super().__init__()
        # Initialize temperature to 1.0 (no scaling)
        self.temperature = nn.Parameter(torch.ones(1) * 1.0)
    
    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        """Scale logits by temperature and return probabilities."""
        return torch.sigmoid(logits / self.temperature)
    
    def calibrate_logits(self, logits: torch.Tensor) -> torch.Tensor:
        """Scale logits by temperature (keep as logits)."""
        return logits / self.temperature
    
    def fit(
        self,
        model: nn.Module,
        val_loader: DataLoader,
        device: torch.device,
        max_iter: int = 50,
        lr: float = 0.01
    ) -> float:
        """
        Fit temperature parameter using NLL loss on validation set.
        
        Args:
            model: Trained model (in eval mode)
            val_loader: Validation DataLoader
            device: Device to use
            max_iter: Maximum optimization iterations
            lr: Learning rate for temperature optimization
            
        Returns:
            Optimal temperature value
        """
        model.eval()
        self.to(device)
        
        # Collect all logits and labels
        all_logits = []
        all_labels = []
        
        with torch.no_grad():
            for batch in val_loader:
                # Handle different batch formats
                if len(batch) == 2:
                    ecg, labels = batch
                    ecg = ecg.to(device)
                    logits = model(ecg)
                elif len(batch) == 5:
                    ecg, age, sex, features, labels = batch
                    ecg = ecg.to(device)
                    age = age.to(device)
                    sex = sex.to(device)
                    features = features.to(device)
                    logits = model(ecg, age=age, sex=sex, comprehensive_features=features)
                elif len(batch) == 6:
                    ecg, age, sex, features, quality, labels = batch
                    ecg = ecg.to(device)
                    age = age.to(device)
                    sex = sex.to(device)
                    features = features.to(device)
                    quality = quality.to(device)
                    logits = model(ecg, age=age, sex=sex, comprehensive_features=features, quality_signals=quality)
                else:
                    continue
                
                all_logits.append(logits.cpu())
                all_labels.append(labels.unsqueeze(1))
        
        all_logits = torch.cat(all_logits, dim=0).to(device)
        all_labels = torch.cat(all_labels, dim=0).to(device)
        
        # Optimize temperature using NLL (BCE for binary)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = optim.LBFGS([self.temperature], lr=lr, max_iter=max_iter)
        
        def closure():
            optimizer.zero_grad()
            loss = criterion(all_logits / self.temperature, all_labels)
            loss.backward()
            return loss
        
        optimizer.step(closure)
        
        optimal_temp = self.temperature.item()
        logger.info(f"Temperature scaling: T = {optimal_temp:.4f}")
        
        return optimal_temp


def compute_ece(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 10
) -> float:
    """
    Compute Expected Calibration Error.
    
    Lower ECE = better calibration.
    
    Args:
        probs: Predicted probabilities
        labels: True labels (0 or 1)
        n_bins: Number of bins
        
    Returns:
        ECE value
    """
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    
    ece = 0.0
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = (probs > bin_lower) & (probs <= bin_upper)
        prop_in_bin = in_bin.mean()
        
        if prop_in_bin > 0:
            avg_confidence = probs[in_bin].mean()
            avg_accuracy = labels[in_bin].mean()
            ece += np.abs(avg_confidence - avg_accuracy) * prop_in_bin
    
    return ece


def isotonic_calibration(
    probs: np.ndarray,
    labels: np.ndarray
) -> Tuple[np.ndarray, 'IsotonicRegression']:
    """
    Apply isotonic regression calibration.
    
    Often better than temperature scaling for medical data.
    
    Args:
        probs: Predicted probabilities (training/val set)
        labels: True labels
        
    Returns:
        Calibrated probabilities and fitted calibrator
    """
    from sklearn.isotonic import IsotonicRegression
    
    calibrator = IsotonicRegression(out_of_bounds='clip')
    calibrator.fit(probs, labels)
    
    calibrated = calibrator.predict(probs)
    return calibrated, calibrator


class PlattScaling(nn.Module):
    """
    Platt scaling (logistic calibration).
    
    Fits a sigmoid with learned A, B parameters:
        P(y=1|x) = 1 / (1 + exp(A * f(x) + B))
    
    Better than temperature scaling for imbalanced data.
    """
    
    def __init__(self):
        super().__init__()
        self.A = nn.Parameter(torch.ones(1))
        self.B = nn.Parameter(torch.zeros(1))
    
    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        """Apply Platt scaling to logits."""
        return torch.sigmoid(self.A * logits + self.B)
    
    def fit(
        self,
        model: nn.Module,
        val_loader: DataLoader,
        device: torch.device,
        max_iter: int = 100,
        lr: float = 0.01
    ) -> Tuple[float, float]:
        """
        Fit Platt scaling parameters.
        
        Returns:
            Tuple of (A, B) parameters
        """
        model.eval()
        self.to(device)
        
        # Collect all logits and labels
        all_logits = []
        all_labels = []
        
        with torch.no_grad():
            for batch in val_loader:
                if len(batch) == 5:
                    ecg, age, sex, features, labels = batch
                    ecg = ecg.to(device)
                    age = age.to(device)
                    sex = sex.to(device)
                    features = features.to(device)
                    logits = model(ecg, age=age, sex=sex, comprehensive_features=features)
                else:
                    continue
                
                all_logits.append(logits.cpu())
                all_labels.append(labels.unsqueeze(1))
        
        all_logits = torch.cat(all_logits, dim=0).to(device)
        all_labels = torch.cat(all_labels, dim=0).to(device)
        
        # Optimize using BCE loss
        criterion = nn.BCELoss()
        optimizer = optim.Adam([self.A, self.B], lr=lr)
        
        for _ in range(max_iter):
            optimizer.zero_grad()
            probs = self.forward(all_logits)
            loss = criterion(probs, all_labels)
            loss.backward()
            optimizer.step()
        
        logger.info(f"Platt scaling: A = {self.A.item():.4f}, B = {self.B.item():.4f}")
        
        return self.A.item(), self.B.item()

