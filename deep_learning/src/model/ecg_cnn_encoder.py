"""
ECGCNNEncoder: Compact 1D CNN for ECG-only POAF prediction.

Input: (B, 12, 600) - 12-lead ECG window
Output: (B, 1) - logit for POAF risk
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

try:
    from .cnn_frontend import ResidualBlock1D
except ImportError:
    from cnn_frontend import ResidualBlock1D


class ECGCNNEncoder(nn.Module):
    """
    Compact 1D CNN encoder for ECG windows.
    
    Architecture:
    - Block 1: Conv(12→32, k=7, s=1) + BN + ReLU
    - Block 2: Conv(32→64, k=5, s=2) + BN + ReLU
    - Block 3: ResidualBlock(64→64, k=3, s=1)
    - Block 4: Conv(64→128, k=5, s=2) + BN + ReLU
    - Block 5: ResidualBlock(128→128, k=3, s=1)
    - Global Pooling: AdaptiveAvgPool1d(1)
    - Classifier: Linear(128→64) + ReLU + Dropout(0.3) + Linear(64→1)
    
    Total parameters: ~2-3M
    """
    
    def __init__(
        self,
        in_channels: int = 12,
        dropout: float = 0.3
    ):
        super().__init__()
        
        # Block 1 - Initial Stem
        self.block1 = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=7, stride=1, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True)
        )
        
        # Block 2 - Early Feature Extraction
        self.block2 = nn.Sequential(
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True)
        )
        
        # Block 3 - Residual Block #1 (64 filters)
        self.block3 = ResidualBlock1D(
            in_channels=64,
            out_channels=64,
            kernel_size=3,
            stride=1,
            dropout=0.0  # No dropout in residual blocks for this architecture
        )
        
        # Block 4 - Mid-level Expansion
        self.block4 = nn.Sequential(
            nn.Conv1d(64, 128, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True)
        )
        
        # Block 5 - Residual Block #2 (128 filters)
        self.block5 = ResidualBlock1D(
            in_channels=128,
            out_channels=128,
            kernel_size=3,
            stride=1,
            dropout=0.0
        )
        
        # Global Temporal Pooling
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        
        # Embedding layer (outputs embeddings for patient-level pooling)
        self.embedding_dim = 128
        self.embedding = nn.Sequential(
            nn.Flatten(),  # (B, 128)
            nn.Linear(128, self.embedding_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.3)  # Light dropout for embeddings
        )
        
        # Classifier Head - used only after patient-level pooling
        self.classifier = nn.Sequential(
            nn.Linear(self.embedding_dim, 96),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(96, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, 1)  # logits
        )
    
    def forward(self, x: torch.Tensor, return_embedding: bool = False) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (B, 12, 600)
            return_embedding: If True, return embeddings instead of logits
            
        Returns:
            If return_embedding=True: (B, embedding_dim) embeddings
            If return_embedding=False: (B, 1) logits (for backward compatibility)
        """
        # x: (B, 12, 600)
        x = self.block1(x)   # (B, 32, 600)
        x = self.block2(x)  # (B, 64, 300) - stride=2
        x = self.block3(x)  # (B, 64, 300)
        x = self.block4(x)  # (B, 128, 150) - stride=2
        x = self.block5(x)   # (B, 128, 150)
        
        # Global pooling
        x = self.global_pool(x)  # (B, 128, 1)
        
        # Get embeddings
        embeddings = self.embedding(x)  # (B, embedding_dim)
        
        if return_embedding:
            return embeddings
        
        # Classifier (for backward compatibility)
        logits = self.classifier(embeddings)  # (B, 1)
        
        return logits
    
    def get_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        """Get embeddings for patient-level pooling."""
        return self.forward(x, return_embedding=True)
    
    def count_parameters(self) -> int:
        """Count total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

