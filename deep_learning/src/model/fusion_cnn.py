"""
Fusion model combining CNN encoder with engineered features.

Architecture:
- CNN encoder (InceptionTime-style) → embedding
- Concatenate with engineered features (fiducial-based P-wave features)
- MLP classifier
"""

import torch
import torch.nn as nn
from typing import Optional
from .inception_cnn import InceptionTimeCNN


class FusionCNN(nn.Module):
    """
    Fusion model: CNN + Engineered Features.
    
    Args:
        cnn_model: CNN encoder (InceptionTimeCNN or None to create new)
        engineered_feature_dim: Dimension of engineered features (default: 7 for P-wave features)
        clinical_feature_dim: Dimension of clinical features (default: 2 for gender + age)
        dropout: Dropout rate
    """
    
    def __init__(
        self,
        cnn_model: Optional[nn.Module] = None,
        engineered_feature_dim: int = 7,  # P-wave fiducial features
        clinical_feature_dim: int = 2,  # gender + age
        dropout: float = 0.25
    ):
        super().__init__()
        
        # CNN encoder
        if cnn_model is None:
            self.cnn = InceptionTimeCNN(
                in_channels=12,
                base_channels=32,
                num_blocks=3,
                use_se=True,
                dropout=dropout
            )
        else:
            self.cnn = cnn_model
        
        cnn_embedding_dim = self.cnn.embedding_dim
        
        # Combined feature dimension
        combined_dim = cnn_embedding_dim + engineered_feature_dim + clinical_feature_dim
        
        # Classifier head (lightweight MLP)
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
        engineered_features: Optional[torch.Tensor] = None,
        clinical_features: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: ECG tensor (batch, 12, length)
            engineered_features: Engineered features (batch, 7) or None
            clinical_features: Clinical features (batch, 2) or None
        
        Returns:
            Logits (batch, 1)
        """
        batch_size = x.size(0)
        
        # CNN embedding
        cnn_embedding = self.cnn.get_embedding(x)  # (batch, cnn_dim)
        
        # Concatenate features
        features_list = [cnn_embedding]
        
        if engineered_features is not None:
            features_list.append(engineered_features)
        else:
            # Use zeros if not provided
            zeros = torch.zeros(batch_size, 7, device=x.device)
            features_list.append(zeros)
        
        if clinical_features is not None:
            features_list.append(clinical_features)
        else:
            zeros = torch.zeros(batch_size, 2, device=x.device)
            features_list.append(zeros)
        
        combined = torch.cat(features_list, dim=1)  # (batch, combined_dim)
        
        # Classifier
        logits = self.classifier(combined)
        
        return logits
    
    def get_embedding(
        self,
        x: torch.Tensor,
        engineered_features: Optional[torch.Tensor] = None,
        clinical_features: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Get combined embedding (before classifier)."""
        batch_size = x.size(0)
        cnn_embedding = self.cnn.get_embedding(x)
        
        features_list = [cnn_embedding]
        if engineered_features is not None:
            features_list.append(engineered_features)
        else:
            features_list.append(torch.zeros(batch_size, 7, device=x.device))
        
        if clinical_features is not None:
            features_list.append(clinical_features)
        else:
            features_list.append(torch.zeros(batch_size, 2, device=x.device))
        
        return torch.cat(features_list, dim=1)
