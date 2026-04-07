"""
CNN-Transformer Hybrid Model for POAF Prediction.

Combines CNN frontend for local feature extraction with Transformer
encoder for long-range temporal dependencies.
"""

import torch
import torch.nn as nn
from typing import Optional
from .cnn_frontend import CNNFrontend
from .transformer_encoder import TransformerEncoder


class CNNTransformer(nn.Module):
    """
    CNN-Transformer hybrid model for ECG classification.
    
    Architecture:
    - CNN frontend: (12, 5000) -> (channels, ~300)
    - Transpose: (channels, ~300) -> (~300, channels)
    - Transformer: (~300, channels) -> (~300, channels)
    - Mean pooling: (~300, channels) -> (channels,)
    - Classifier: (channels,) -> (1,)
    """
    
    def __init__(
        self,
        in_channels: int = 12,
        cnn_base_channels: int = 64,
        cnn_kernel_size: int = 15,
        transformer_d_model: int = 512,
        transformer_nhead: int = 8,
        transformer_num_layers: int = 4,
        transformer_dim_feedforward: int = 2048,
        dropout: float = 0.1,
        target_length: Optional[int] = 5000,
        use_transformer: bool = True
    ):
        super().__init__()
        
        self.use_transformer = use_transformer
        
        # CNN Frontend
        self.cnn_frontend = CNNFrontend(
            in_channels=in_channels,
            base_channels=cnn_base_channels,
            kernel_size=cnn_kernel_size,
            dropout=dropout,
            target_length=target_length
        )
        
        cnn_out_channels = self.cnn_frontend.out_channels
        
        if use_transformer:
            # Project CNN output to transformer dimension
            self.cnn_to_transformer = nn.Linear(cnn_out_channels, transformer_d_model)
            
            # Transformer Encoder
            self.transformer = TransformerEncoder(
                d_model=transformer_d_model,
                nhead=transformer_nhead,
                num_layers=transformer_num_layers,
                dim_feedforward=transformer_dim_feedforward,
                dropout=dropout,
                max_len=1000  # Should be >= reduced sequence length
            )
            
            # Classifier head (for transformer)
            feature_dim = transformer_d_model
            self.classifier = nn.Sequential(
                nn.Linear(feature_dim, 256),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(256, 128),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(128, 1)
            )
        else:
            # CNN-only mode: Global average pooling + classifier
            self.adaptive_pool = nn.AdaptiveAvgPool1d(1)
            
            # Classifier head (for CNN-only)
            feature_dim = cnn_out_channels
            self.classifier = nn.Sequential(
                nn.Linear(feature_dim, 256),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(256, 128),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(128, 1)
            )
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch, 12, 5000)
            
        Returns:
            Logits tensor of shape (batch, 1)
        """
        # CNN frontend: (batch, 12, 5000) -> (batch, channels, reduced_len)
        x = self.cnn_frontend(x)  # (batch, channels, seq_len)
        
        if self.use_transformer:
            # Transpose: (batch, channels, seq_len) -> (batch, seq_len, channels)
            x = x.transpose(1, 2)  # (batch, seq_len, channels)
            
            # Project to transformer dimension
            x = self.cnn_to_transformer(x)  # (batch, seq_len, d_model)
            
            # Transformer: (batch, seq_len, d_model) -> (batch, seq_len, d_model)
            x = self.transformer(x)  # (batch, seq_len, d_model)
            
            # Mean pooling over sequence dimension
            x = x.mean(dim=1)  # (batch, d_model)
        else:
            # CNN-only: Global average pooling over sequence dimension
            x = self.adaptive_pool(x)  # (batch, channels, 1)
            x = x.squeeze(-1)  # (batch, channels)
        
        # Classifier
        x = self.dropout(x)
        logits = self.classifier(x)  # (batch, 1)
        
        return logits
    
    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract features before classifier head.
        
        Args:
            x: Input tensor of shape (batch, 12, 5000)
            
        Returns:
            Features tensor of shape (batch, d_model)
        """
        with torch.no_grad():
            x = self.cnn_frontend(x)
            x = x.transpose(1, 2)
            x = self.cnn_to_transformer(x)
            x = self.transformer(x)
            x = x.mean(dim=1)
        return x

