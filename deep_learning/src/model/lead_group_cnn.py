"""
Lead-group fusion CNN for POAF prediction.

Separates atrial leads (II, V1, aVF) from remaining leads for better
atrial signal preservation.
"""

import torch
import torch.nn as nn
from typing import Optional
from .median_beat_cnn import ResidualBlock1D


class LeadGroupFusionCNN(nn.Module):
    """
    Lead-group fusion CNN with clinical features support.
    
    Architecture:
    - Branch A: Atrial leads [II, V1, aVF] (indices 1, 5, 6)
    - Branch B: Remaining 9 leads
    - Each branch: small CNN → global pooling → embedding
    - Concatenate embeddings + clinical features → classifier
    
    Args:
        clinical_feature_dim: Dimension of clinical features (default: 2 for gender + age)
        dropout: Dropout rate
    """
    
    def __init__(
        self,
        clinical_feature_dim: int = 2,  # gender + age_at_surgery
        dropout: float = 0.25,
        kernel_size: int = 7
    ):
        super().__init__()
        
        self.clinical_feature_dim = clinical_feature_dim
        
        # Atrial leads: II (1), aVF (5), V1 (6)
        atrial_lead_indices = [1, 5, 6]
        self.register_buffer('atrial_indices', torch.tensor(atrial_lead_indices, dtype=torch.long))
        
        # Branch A: Atrial leads (3 leads)
        self.atrial_branch = nn.Sequential(
            nn.Conv1d(3, 32, kernel_size, stride=1, padding=kernel_size // 2, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            ResidualBlock1D(32, 32, kernel_size=kernel_size, stride=2, dropout=dropout),
            ResidualBlock1D(32, 64, kernel_size=kernel_size, stride=2, dropout=dropout),
            nn.AdaptiveAvgPool1d(1)
        )
        
        # Branch B: Remaining leads (9 leads)
        self.remaining_branch = nn.Sequential(
            nn.Conv1d(9, 32, kernel_size, stride=1, padding=kernel_size // 2, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            ResidualBlock1D(32, 32, kernel_size=kernel_size, stride=2, dropout=dropout),
            ResidualBlock1D(32, 64, kernel_size=kernel_size, stride=2, dropout=dropout),
            nn.AdaptiveAvgPool1d(1)
        )
        
        # Combined feature dimension: 64 (atrial) + 64 (remaining) + clinical
        combined_dim = 64 + 64 + clinical_feature_dim
        
        # Classifier head
        self.classifier = nn.Sequential(
            nn.Linear(combined_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, 1)
        )
    
    def forward(
        self,
        x: torch.Tensor,
        clinical_features: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch, 12, T)
            clinical_features: Clinical features tensor of shape (batch, 2) or None
                              [gender, age_at_surgery_normalized]
        
        Returns:
            Logits of shape (batch, 1)
        """
        batch_size = x.size(0)
        
        # Split leads
        atrial_leads = x.index_select(1, self.atrial_indices)  # (batch, 3, T)
        
        # Get remaining lead indices
        all_indices = torch.arange(12, device=x.device)
        remaining_indices = all_indices[~torch.isin(all_indices, self.atrial_indices)]
        remaining_leads = x.index_select(1, remaining_indices)  # (batch, 9, T)
        
        # Process through branches
        atrial_embedding = self.atrial_branch(atrial_leads).squeeze(-1)  # (batch, 64)
        remaining_embedding = self.remaining_branch(remaining_leads).squeeze(-1)  # (batch, 64)
        
        # Concatenate embeddings
        combined = torch.cat([atrial_embedding, remaining_embedding], dim=1)  # (batch, 128)
        
        # Add clinical features if provided
        if clinical_features is not None:
            combined = torch.cat([combined, clinical_features], dim=1)  # (batch, 130)
        else:
            # If no clinical features, use zeros
            zeros = torch.zeros(batch_size, self.clinical_feature_dim, device=x.device)
            combined = torch.cat([combined, zeros], dim=1)
        
        # Classifier
        logits = self.classifier(combined)
        
        return logits
    
    def get_embedding(
        self,
        x: torch.Tensor,
        clinical_features: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Get embedding vector (before classifier).
        
        Args:
            x: Input tensor of shape (batch, 12, T)
            clinical_features: Clinical features tensor of shape (batch, 2) or None
        
        Returns:
            Embedding tensor of shape (batch, 128 + clinical_feature_dim)
        """
        batch_size = x.size(0)
        
        # Split leads
        atrial_leads = x.index_select(1, self.atrial_indices)
        all_indices = torch.arange(12, device=x.device)
        remaining_indices = all_indices[~torch.isin(all_indices, self.atrial_indices)]
        remaining_leads = x.index_select(1, remaining_indices)
        
        # Process through branches
        atrial_embedding = self.atrial_branch(atrial_leads).squeeze(-1)
        remaining_embedding = self.remaining_branch(remaining_leads).squeeze(-1)
        
        # Concatenate
        combined = torch.cat([atrial_embedding, remaining_embedding], dim=1)
        
        # Add clinical features
        if clinical_features is not None:
            combined = torch.cat([combined, clinical_features], dim=1)
        else:
            zeros = torch.zeros(batch_size, self.clinical_feature_dim, device=x.device)
            combined = torch.cat([combined, zeros], dim=1)
        
        return combined
