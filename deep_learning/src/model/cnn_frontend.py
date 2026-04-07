"""
CNN Frontend for ECG feature extraction.

Extracts local features from ECG signals using 1D convolutions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock1D(nn.Module):
    """1D Residual block for CNN frontend."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 7,
        stride: int = 1,
        dropout: float = 0.1
    ):
        super().__init__()
        self.conv1 = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=kernel_size // 2
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(
            out_channels, out_channels, kernel_size,
            stride=1, padding=kernel_size // 2
        )
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.dropout = nn.Dropout(dropout)
        
        # Shortcut connection
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, 1, stride=stride),
                nn.BatchNorm1d(out_channels)
            )
        else:
            self.shortcut = nn.Identity()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out)
        out = self.dropout(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        out += residual
        out = F.relu(out)
        
        return out


class CNNFrontend(nn.Module):
    """
    CNN Frontend for ECG signal processing.
    
    Takes (batch, 12, 5000) input and outputs (batch, channels, reduced_length).
    """
    
    def __init__(
        self,
        in_channels: int = 12,
        base_channels: int = 64,
        kernel_size: int = 15,
        dropout: float = 0.1,
        target_length: int = 5000
    ):
        super().__init__()
        
        # Initial convolution
        self.initial_conv = nn.Sequential(
            nn.Conv1d(
                in_channels, base_channels, kernel_size,
                stride=2, padding=kernel_size // 2
            ),
            nn.BatchNorm1d(base_channels),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Residual blocks with downsampling
        self.res_blocks = nn.ModuleList([
            ResidualBlock1D(base_channels, base_channels, kernel_size, stride=1, dropout=dropout),
            ResidualBlock1D(base_channels, base_channels * 2, kernel_size, stride=2, dropout=dropout),
            ResidualBlock1D(base_channels * 2, base_channels * 2, kernel_size, stride=1, dropout=dropout),
            ResidualBlock1D(base_channels * 2, base_channels * 4, kernel_size, stride=2, dropout=dropout),
            ResidualBlock1D(base_channels * 4, base_channels * 4, kernel_size, stride=1, dropout=dropout),
            ResidualBlock1D(base_channels * 4, base_channels * 8, kernel_size, stride=2, dropout=dropout),
        ])
        
        self.out_channels = base_channels * 8
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch, 12, length)
            
        Returns:
            Output tensor of shape (batch, channels, reduced_length)
        """
        # x: (batch, 12, 5000)
        x = self.initial_conv(x)  # (batch, 64, 2500)
        
        for block in self.res_blocks:
            x = block(x)
        
        # After 3 stride=2 operations: 5000 -> 2500 -> 1250 -> 625 -> 312
        return x

