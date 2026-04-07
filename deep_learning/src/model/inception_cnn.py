"""
Multi-scale/InceptionTime-style 1D CNN for ECG classification.

Uses parallel convolutional branches with different kernel sizes to capture
multi-scale temporal patterns, with optional SE (Squeeze-and-Excitation) attention.
"""

import torch
import torch.nn as nn
from typing import Optional


class SEBlock(nn.Module):
    """Squeeze-and-Excitation attention block."""
    
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.squeeze = nn.AdaptiveAvgPool1d(1)
        self.excitation = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, channels, length)
        Returns:
            x: (batch, channels, length) with channel-wise attention
        """
        b, c, l = x.size()
        y = self.squeeze(x).squeeze(-1)  # (batch, channels)
        y = self.excitation(y).unsqueeze(-1)  # (batch, channels, 1)
        return x * y


class InceptionBlock1D(nn.Module):
    """Inception-style block with parallel convolutions."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_sizes: list = [7, 15, 31],
        use_se: bool = True,
        dropout: float = 0.1
    ):
        super().__init__()
        
        # Parallel branches with different kernel sizes
        self.branches = nn.ModuleList()
        branch_out = out_channels // len(kernel_sizes)
        remaining = out_channels - (branch_out * len(kernel_sizes))
        
        for i, ksize in enumerate(kernel_sizes):
            # Last branch gets remaining channels
            branch_channels = branch_out + (remaining if i == len(kernel_sizes) - 1 else 0)
            
            branch = nn.Sequential(
                nn.Conv1d(
                    in_channels, branch_channels, ksize,
                    padding=ksize // 2, bias=False
                ),
                nn.BatchNorm1d(branch_channels),
                nn.ReLU(inplace=True)
            )
            self.branches.append(branch)
        
        # SE attention (optional)
        self.use_se = use_se
        if use_se:
            self.se = SEBlock(out_channels, reduction=8)
        
        # Output projection
        self.conv_out = nn.Sequential(
            nn.Conv1d(out_channels, out_channels, 1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Parallel branches
        branch_outputs = [branch(x) for branch in self.branches]
        # Concatenate
        out = torch.cat(branch_outputs, dim=1)
        
        # SE attention
        if self.use_se:
            out = self.se(out)
        
        # Output projection
        out = self.conv_out(out)
        
        return out


class ResidualInceptionBlock1D(nn.Module):
    """Residual Inception block."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_sizes: list = [7, 15, 31],
        stride: int = 1,
        use_se: bool = True,
        dropout: float = 0.1
    ):
        super().__init__()
        
        # Add stride to first conv in inception block if needed
        # For simplicity, we'll add a stride-2 pooling after inception if stride=2
        self.inception = InceptionBlock1D(
            in_channels, out_channels, kernel_sizes, use_se, dropout
        )
        
        # Add pooling if stride > 1
        if stride > 1:
            self.pool = nn.MaxPool1d(kernel_size=stride, stride=stride)
        else:
            self.pool = nn.Identity()
        
        # Skip connection
        if stride != 1 or in_channels != out_channels:
            self.skip = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, 1, bias=False),
                nn.BatchNorm1d(out_channels)
            )
            if stride > 1:
                self.skip_pool = nn.MaxPool1d(kernel_size=stride, stride=stride)
            else:
                self.skip_pool = nn.Identity()
        else:
            self.skip = nn.Identity()
            self.skip_pool = nn.Identity()
        
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.skip(x)
        identity = self.skip_pool(identity)
        out = self.inception(x)
        out = self.pool(out)
        out = out + identity
        out = self.relu(out)
        return out


class InceptionTimeCNN(nn.Module):
    """
    Multi-scale InceptionTime-style 1D CNN for ECG classification.
    
    Architecture:
    - Initial conv: 12 -> base_channels
    - Inception blocks with residual connections
    - Global average pooling
    - Classifier head
    
    Args:
        in_channels: Input channels (12 for 12-lead ECG)
        base_channels: Base number of channels (default: 32)
        num_blocks: Number of Inception blocks (default: 3)
        use_se: Whether to use SE attention (default: True)
        dropout: Dropout rate (default: 0.25)
    """
    
    def __init__(
        self,
        in_channels: int = 12,
        base_channels: int = 32,
        num_blocks: int = 3,
        use_se: bool = True,
        dropout: float = 0.25
    ):
        super().__init__()
        
        # Initial conv
        self.initial_conv = nn.Sequential(
            nn.Conv1d(in_channels, base_channels, 7, padding=3, bias=False),
            nn.BatchNorm1d(base_channels),
            nn.ReLU(inplace=True)
        )
        
        # Inception blocks
        self.blocks = nn.ModuleList()
        current_channels = base_channels
        
        for i in range(num_blocks):
            # Increase channels gradually
            out_channels = base_channels * (2 ** min(i, 2))  # 32, 64, 128, 128, ...
            stride = 2 if i > 0 and i % 2 == 0 else 1  # Downsample every 2 blocks
            
            block = ResidualInceptionBlock1D(
                current_channels,
                out_channels,
                kernel_sizes=[7, 15, 31],
                stride=stride,
                use_se=use_se,
                dropout=dropout
            )
            self.blocks.append(block)
            current_channels = out_channels
        
        # Global pooling
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        
        # Project to 128-D embedding
        self.embedding_proj = nn.Sequential(
            nn.Linear(current_channels, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2)
        )
        
        # Store embedding dimension
        self.embedding_dim = 128
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, 12, length)
        Returns:
            embedding: (batch, 128)
        """
        x = self.initial_conv(x)
        
        for block in self.blocks:
            x = block(x)
        
        x = self.global_pool(x)  # (batch, channels, 1)
        x = x.squeeze(-1)  # (batch, channels)
        x = self.embedding_proj(x)  # (batch, 128)
        
        return x
    
    def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """Get embedding vector (before classifier)."""
        x = self.initial_conv(x)
        for block in self.blocks:
            x = block(x)
        x = self.global_pool(x)
        x = x.squeeze(-1)
        x = self.embedding_proj(x)  # (batch, 128)
        return x
