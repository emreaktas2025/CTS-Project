"""
CNN architecture for single median-beat POAF prediction.

A compact ResNet-style 1D CNN optimized for a single median beat per ECG.
Designed to capture P-wave and QRS morphology for POAF prediction.
"""

import torch
import torch.nn as nn
from typing import Optional


class ResidualBlock1D(nn.Module):
    """Residual block for 1D CNN."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 7,
        stride: int = 1,
        dropout: float = 0.1
    ):
        super().__init__()
        
        # Main path
        self.conv1 = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=kernel_size // 2, bias=False
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu1 = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv1d(
            out_channels, out_channels, kernel_size,
            stride=1, padding=kernel_size // 2, bias=False
        )
        self.bn2 = nn.BatchNorm1d(out_channels)
        
        # Skip connection
        if stride != 1 or in_channels != out_channels:
            self.skip = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels)
            )
        else:
            self.skip = nn.Identity()
        
        self.relu2 = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.skip(x)
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu1(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        out = out + identity
        out = self.relu2(out)
        out = self.dropout(out)
        
        return out


class MedianBeatECGCNN(nn.Module):
    """
    Compact ResNet-style 1D CNN for single median-beat POAF prediction.
    
    Architecture:
    - Input: (batch, 12, T) where T is the aligned window length
    - Initial Conv block: 12 -> 32 channels
    - Residual Block #1: 32 -> 32 channels (optional stride 2)
    - Residual Block #2: 32 -> 32 channels (optional stride 2)
    - Residual Block #3: 32 -> 64 channels (stride 2)
    - Global temporal pooling: AdaptiveAvgPool1d(1)
    - Classifier head: Linear layers with dropout
    
    The model exposes:
    - forward(): Returns logits (batch, 1)
    - get_embedding(): Returns embedding vector (batch, C) for downstream analysis
    """
    
    def __init__(
        self,
        in_channels: int = 12,
        initial_channels: int = 64,  # Increased from 32
        num_residual_blocks: int = 4,  # Increased from 3
        kernel_size: int = 7,
        dropout: float = 0.25,  # Reduced from 0.3
        embedding_dim: Optional[int] = None
    ):
        super().__init__()
        
        self.embedding_dim = embedding_dim or initial_channels
        
        # Initial Conv block
        self.initial_conv = nn.Sequential(
            nn.Conv1d(
                in_channels, initial_channels, kernel_size,
                stride=1, padding=kernel_size // 2, bias=False
            ),
            nn.BatchNorm1d(initial_channels),
            nn.ReLU(inplace=True)
        )
        
        # Residual blocks - Enhanced architecture
        self.residual_blocks = nn.ModuleList()
        
        # Block 1: 64 -> 64 (no downsampling, preserve temporal resolution)
        self.residual_blocks.append(
            ResidualBlock1D(
                initial_channels, initial_channels,
                kernel_size=kernel_size, stride=1, dropout=dropout
            )
        )
        
        # Block 2: 64 -> 64 (downsample by 2)
        if num_residual_blocks >= 2:
            self.residual_blocks.append(
                ResidualBlock1D(
                    initial_channels, initial_channels,
                    kernel_size=kernel_size, stride=2, dropout=dropout
                )
            )
        
        # Block 3: 64 -> 128 (downsample by 2, increase channels)
        if num_residual_blocks >= 3:
            self.residual_blocks.append(
                ResidualBlock1D(
                    initial_channels, initial_channels * 2,
                    kernel_size=kernel_size, stride=2, dropout=dropout
                )
            )
            current_channels = initial_channels * 2
        else:
            current_channels = initial_channels
        
        # Block 4: 128 -> 128 (optional, no downsampling)
        if num_residual_blocks >= 4:
            self.residual_blocks.append(
                ResidualBlock1D(
                    current_channels, current_channels,
                    kernel_size=kernel_size, stride=1, dropout=dropout
                )
            )
        
        final_channels = current_channels
        
        # Global temporal pooling
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        
        # Enhanced classifier head (deeper)
        self.classifier = nn.Sequential(
            nn.Linear(final_channels, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.5),  # Less dropout in second layer
            nn.Linear(64, 1)
        )
        
        # Store embedding dimension for get_embedding()
        self.embedding_dim = final_channels
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch, 12, T)
            
        Returns:
            Logits of shape (batch, 1)
        """
        # Initial conv
        x = self.initial_conv(x)
        
        # Residual blocks
        for block in self.residual_blocks:
            x = block(x)
        
        # Global pooling
        x = self.global_pool(x)  # (batch, C, 1)
        x = x.squeeze(-1)  # (batch, C)
        
        # Classifier
        logits = self.classifier(x)
        
        return logits
    
    def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get embedding vector (penultimate layer) for downstream analysis.
        
        Args:
            x: Input tensor of shape (batch, 12, T)
            
        Returns:
            Embedding tensor of shape (batch, embedding_dim)
        """
        # Initial conv
        x = self.initial_conv(x)
        
        # Residual blocks
        for block in self.residual_blocks:
            x = block(x)
        
        # Global pooling
        x = self.global_pool(x)  # (batch, C, 1)
        x = x.squeeze(-1)  # (batch, C)
        
        return x


class HybridMedianBeatECGCNN(nn.Module):
    """
    Hybrid model combining CNN embedding with P-wave features.
    
    Architecture:
    - CNN backbone: extracts learned features from median beat
    - P-wave features: hand-crafted features (duration, dispersion, PTF-V1, etc.)
    - Concatenation: [CNN embedding, P-wave features]
    - Classifier head: Linear layers
    
    Args:
        cnn_model: MedianBeatECGCNN instance (or None to create new)
        pwave_feature_dim: Dimension of P-wave feature vector (default: 7)
        dropout: Dropout rate
    """
    
    def __init__(
        self,
        cnn_model: Optional[MedianBeatECGCNN] = None,
        pwave_feature_dim: int = 7,
        dropout: float = 0.3
    ):
        super().__init__()
        
        # CNN backbone
        if cnn_model is None:
            self.cnn = MedianBeatECGCNN()
        else:
            self.cnn = cnn_model
        
        # Get CNN embedding dimension
        cnn_embedding_dim = self.cnn.embedding_dim
        
        # Combined feature dimension
        combined_dim = cnn_embedding_dim + pwave_feature_dim
        
        # Hybrid classifier head
        self.classifier = nn.Sequential(
            nn.Linear(combined_dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, 1)
        )
    
    def forward(
        self,
        x: torch.Tensor,
        pwave_features: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input ECG tensor of shape (batch, 12, T)
            pwave_features: P-wave feature vector of shape (batch, F) or None
            
        Returns:
            Logits of shape (batch, 1)
        """
        # Get CNN embedding
        cnn_embedding = self.cnn.get_embedding(x)  # (batch, C)
        
        if pwave_features is not None:
            # Concatenate CNN embedding with P-wave features
            combined = torch.cat([cnn_embedding, pwave_features], dim=1)  # (batch, C+F)
        else:
            # If no P-wave features provided, use only CNN embedding
            combined = cnn_embedding
        
        # Classifier
        logits = self.classifier(combined)
        
        return logits
    
    def get_embedding(
        self,
        x: torch.Tensor,
        pwave_features: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Get combined embedding (CNN + P-wave features).
        
        Args:
            x: Input ECG tensor of shape (batch, 12, T)
            pwave_features: P-wave feature vector of shape (batch, F) or None
            
        Returns:
            Combined embedding of shape (batch, C+F) or (batch, C)
        """
        cnn_embedding = self.cnn.get_embedding(x)
        
        if pwave_features is not None:
            return torch.cat([cnn_embedding, pwave_features], dim=1)
        else:
            return cnn_embedding
