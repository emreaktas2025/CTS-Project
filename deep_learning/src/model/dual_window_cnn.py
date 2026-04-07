"""
Dual-Window Fusion CNN for POAF Prediction.

Architecture:
- P-wave branch: InceptionTime CNN (12, 275) → 128-D embedding
- QRS/T branch: InceptionTime CNN (12, 225) → 128-D embedding  
- Clinical branch: Age (z-scored) + Sex (-0.5/+0.5) → 12-D embedding
- Fusion: Concatenate [128 + 128 + 12] = 268-D → MLP (268 → 96 → 1)

The dual-window approach separates atrial (P-wave) from ventricular (QRS/T) signals,
allowing the CNN to learn discriminative features from each independently.
"""

import torch
import torch.nn as nn
from typing import Optional
from .inception_cnn import InceptionTimeCNN


class DualWindowFusionCNN(nn.Module):
    """
    Dual-window fusion CNN for POAF prediction.
    
    Uses two identical InceptionTime CNN branches to process P-wave and QRS/T 
    windows separately, then fuses with clinical features for final prediction.
    
    Args:
        base_channels: Base channels for InceptionTime CNN (default: 32)
        num_blocks: Number of InceptionTime blocks (default: 3)
        ecg_dropout: Dropout rate for ECG branches (default: 0.2)
        fusion_dropout: Dropout rate for fusion MLP (default: 0.3)
        clinical_dim: Dimension of clinical embedding (default: 12)
    """
    
    def __init__(
        self,
        base_channels: int = 32,
        num_blocks: int = 3,
        ecg_dropout: float = 0.2,
        fusion_dropout: float = 0.3,
        clinical_dim: int = 12
    ):
        super().__init__()
        
        self.clinical_dim = clinical_dim
        
        # P-wave branch: InceptionTime CNN → 128-D embedding
        self.p_branch = InceptionTimeCNN(
            in_channels=12,
            base_channels=base_channels,
            num_blocks=num_blocks,
            use_se=True,
            dropout=ecg_dropout
        )
        
        # QRS/T branch: InceptionTime CNN → 128-D embedding
        self.qrst_branch = InceptionTimeCNN(
            in_channels=12,
            base_channels=base_channels,
            num_blocks=num_blocks,
            use_se=True,
            dropout=ecg_dropout
        )
        
        # Clinical branch: Age + Sex → 12-D embedding
        # Age: 1 → 8
        self.age_proj = nn.Linear(1, 8)
        # Sex: 1 → 4
        self.sex_proj = nn.Linear(1, 4)
        # BatchNorm + ReLU for clinical features
        self.clinical_bn = nn.BatchNorm1d(clinical_dim)
        self.clinical_relu = nn.ReLU(inplace=True)
        
        # Fusion MLP: [128 (P) + 128 (QRS/T) + 12 (clinical)] = 268-D → 96 → 1
        combined_dim = 128 + 128 + clinical_dim  # 268
        self.fusion_mlp = nn.Sequential(
            nn.Linear(combined_dim, 96),
            nn.ReLU(inplace=True),
            nn.Dropout(fusion_dropout),
            nn.Linear(96, 1)
        )
        
        # Store embedding dimensions for reference
        self.p_embedding_dim = 128
        self.qrst_embedding_dim = 128
    
    def forward(
        self,
        x_p: torch.Tensor,
        x_qrst: torch.Tensor,
        age: Optional[torch.Tensor] = None,
        sex: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x_p: P-wave window tensor (batch, 12, p_length)
            x_qrst: QRS/T window tensor (batch, 12, qrst_length)
            age: Age tensor (batch, 1) - z-scored
            sex: Sex tensor (batch, 1) - encoded as -0.5/+0.5
        
        Returns:
            Logits (batch, 1)
        """
        batch_size = x_p.size(0)
        
        # P-wave branch embedding
        p_embedding = self.p_branch.get_embedding(x_p)  # (batch, 128)
        
        # QRS/T branch embedding
        qrst_embedding = self.qrst_branch.get_embedding(x_qrst)  # (batch, 128)
        
        # Clinical branch
        if age is not None and sex is not None:
            age_embedding = self.age_proj(age)  # (batch, 8)
            sex_embedding = self.sex_proj(sex)  # (batch, 4)
            clinical_embedding = torch.cat([age_embedding, sex_embedding], dim=1)  # (batch, 12)
            
            # Pad to clinical_dim if needed
            if clinical_embedding.size(1) < self.clinical_dim:
                padding = torch.zeros(batch_size, self.clinical_dim - clinical_embedding.size(1), device=x_p.device)
                clinical_embedding = torch.cat([clinical_embedding, padding], dim=1)
            
            clinical_embedding = self.clinical_bn(clinical_embedding)
            clinical_embedding = self.clinical_relu(clinical_embedding)
        else:
            # Use zeros if not provided
            clinical_embedding = torch.zeros(batch_size, self.clinical_dim, device=x_p.device)
        
        # Fusion: concatenate all embeddings
        combined = torch.cat([p_embedding, qrst_embedding, clinical_embedding], dim=1)  # (batch, 268)
        
        # Final classification
        logits = self.fusion_mlp(combined)
        
        return logits
    
    def get_embedding(
        self,
        x_p: torch.Tensor,
        x_qrst: torch.Tensor,
        age: Optional[torch.Tensor] = None,
        sex: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Get combined embedding (before final classifier)."""
        batch_size = x_p.size(0)
        
        p_embedding = self.p_branch.get_embedding(x_p)
        qrst_embedding = self.qrst_branch.get_embedding(x_qrst)
        
        if age is not None and sex is not None:
            age_embedding = self.age_proj(age)
            sex_embedding = self.sex_proj(sex)
            clinical_embedding = torch.cat([age_embedding, sex_embedding], dim=1)
            
            if clinical_embedding.size(1) < self.clinical_dim:
                padding = torch.zeros(batch_size, self.clinical_dim - clinical_embedding.size(1), device=x_p.device)
                clinical_embedding = torch.cat([clinical_embedding, padding], dim=1)
            
            clinical_embedding = self.clinical_bn(clinical_embedding)
            clinical_embedding = self.clinical_relu(clinical_embedding)
        else:
            clinical_embedding = torch.zeros(batch_size, self.clinical_dim, device=x_p.device)
        
        return torch.cat([p_embedding, qrst_embedding, clinical_embedding], dim=1)
    
    def get_branch_embeddings(
        self,
        x_p: torch.Tensor,
        x_qrst: torch.Tensor
    ) -> tuple:
        """Get individual branch embeddings (useful for analysis)."""
        p_embedding = self.p_branch.get_embedding(x_p)
        qrst_embedding = self.qrst_branch.get_embedding(x_qrst)
        return p_embedding, qrst_embedding
