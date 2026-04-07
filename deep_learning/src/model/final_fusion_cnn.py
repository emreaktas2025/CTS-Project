"""
Final recommended architecture for POAF prediction.

Architecture:
- ECG branch: InceptionTime CNN → 128-D embedding
- Clinical branch: Age (z-scored) + Sex (-0.5/+0.5) → 12-D embedding
- Feature branch: Comprehensive features (fiducial + cross-lead + per-lead) → 32-D embedding (or 8-16 for Valve)
- Fusion: Concatenate → MLP (172 → 96 → 1)
- Optional: Learnable sigmoid gates per branch (Valve only)
"""

import torch
import torch.nn as nn
from typing import Optional
from .inception_cnn import InceptionTimeCNN


class FinalFusionCNN(nn.Module):
    """
    Final recommended architecture for POAF prediction with comprehensive features.
    
    Args:
        dropout: Dropout rate for fusion MLP (default: 0.3)
        comprehensive_feature_dim: Dimension of comprehensive features (default: 57)
        use_gates: Whether to use learnable sigmoid gates per branch (Valve only, default: False)
        feature_embedding_dim: Dimension of feature embedding (default: 32, or 8-16 for Valve)
        feature_dropout: Dropout rate for feature branch (default: 0.2, or 0.5 for Valve)
        clinical_dim: Dimension of clinical branch including quality signals (default: 12)
        ecg_base_channels: Base channels for InceptionTime CNN (default: 32, use 64 for ablation)
        ecg_num_blocks: Number of InceptionTime blocks (default: 3, use 4 for ablation)
        ecg_dropout: Dropout rate for ECG branch (default: 0.2, use 0.15 for ablation)
    """
    
    def __init__(
        self, 
        dropout: float = 0.3, 
        comprehensive_feature_dim: int = 62,
        use_gates: bool = False,
        feature_embedding_dim: int = 32,
        feature_dropout: float = 0.2,
        clinical_dim: int = 12,
        ecg_base_channels: int = 32,
        ecg_num_blocks: int = 3,
        ecg_dropout: float = 0.2
    ):
        super().__init__()
        
        self.use_gates = use_gates
        self.clinical_dim = clinical_dim
        
        # ECG branch: InceptionTime CNN → 128-D
        # For ablation mode: use higher capacity (64 channels, 4 blocks)
        self.ecg_branch = InceptionTimeCNN(
            in_channels=12,
            base_channels=ecg_base_channels,
            num_blocks=ecg_num_blocks,
            use_se=True,
            dropout=ecg_dropout
        )
        
        # Clinical branch (Age + Sex + Quality signals)
        # Age: 1 → 8
        self.age_proj = nn.Linear(1, 8)
        # Sex: 1 → 4
        self.sex_proj = nn.Linear(1, 4)
        # Quality signals: 3 → (clinical_dim - 12) if clinical_dim > 12
        if clinical_dim > 12:
            quality_dim = clinical_dim - 12
            self.quality_proj = nn.Linear(3, quality_dim)
        else:
            self.quality_proj = None
        # BatchNorm + ReLU for clinical features
        self.clinical_bn = nn.BatchNorm1d(clinical_dim)
        self.clinical_relu = nn.ReLU(inplace=True)
        
        # Comprehensive feature branch (fiducial + cross-lead + per-lead)
        # Reduced embedding for Valve: 8-16 dims instead of 32
        # If comprehensive_feature_dim=0, skip this branch (ablation mode)
        self.comprehensive_feature_dim = comprehensive_feature_dim
        self.feature_embedding_dim = feature_embedding_dim
        if comprehensive_feature_dim > 0:
            self.comprehensive_feature_proj = nn.Sequential(
                nn.Linear(comprehensive_feature_dim, 64),
                nn.BatchNorm1d(64),
                nn.ReLU(inplace=True),
                nn.Dropout(feature_dropout),  # Higher dropout for Valve (0.5)
                nn.Linear(64, feature_embedding_dim),
                nn.BatchNorm1d(feature_embedding_dim),
                nn.ReLU(inplace=True)
            )
        else:
            self.comprehensive_feature_proj = None
        
        # Learnable sigmoid gates per branch (Valve only)
        if use_gates:
            # ECG gate: init = 1.0 (full strength)
            self.ecg_gate = nn.Parameter(torch.ones(1) * 1.0)
            # Feature gate: init = 0.5 (increased from 0.3 for more feature contribution)
            self.feature_gate = nn.Parameter(torch.ones(1) * 0.5)
            # Clinical gate: init = 0.3 (increased from 0.2)
            self.clinical_gate = nn.Parameter(torch.ones(1) * 0.3)
        else:
            self.ecg_gate = None
            self.feature_gate = None
            self.clinical_gate = None
        
        # Fusion: [ECG(128) + Clinical(clinical_dim) + Features(feature_embedding_dim)] → MLP → 1
        # If no comprehensive features, skip that part of the concatenation
        if comprehensive_feature_dim > 0:
            combined_dim = 128 + clinical_dim + feature_embedding_dim
        else:
            combined_dim = 128 + clinical_dim  # Ablation: ECG + clinical only
        self.fusion_mlp = nn.Sequential(
            nn.Linear(combined_dim, 96),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(96, 1)
        )
    
    def forward(
        self,
        x: torch.Tensor,
        age: Optional[torch.Tensor] = None,
        sex: Optional[torch.Tensor] = None,
        comprehensive_features: Optional[torch.Tensor] = None,
        quality_signals: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: ECG tensor (batch, 12, length)
            age: Age tensor (batch, 1) - z-scored
            sex: Sex tensor (batch, 1) - encoded as -0.5/+0.5 or 0/1
            comprehensive_features: Comprehensive features tensor (batch, feature_dim)
            quality_signals: Quality signals tensor (batch, 3) - [r_peak_fallback, zero_padding_pct, flat_leads]
        
        Returns:
            Logits (batch, 1)
        """
        batch_size = x.size(0)
        
        # ECG branch
        ecg_embedding = self.ecg_branch.get_embedding(x)  # (batch, 128)
        
        # Clinical branch
        if age is not None and sex is not None:
            # Project age and sex
            age_embedding = self.age_proj(age)  # (batch, 8)
            sex_embedding = self.sex_proj(sex)  # (batch, 4)
            
            # Add quality signals if provided
            if quality_signals is not None and self.quality_proj is not None:
                quality_embedding = self.quality_proj(quality_signals)  # (batch, quality_dim)
                clinical_embedding = torch.cat([age_embedding, sex_embedding, quality_embedding], dim=1)
            else:
                clinical_embedding = torch.cat([age_embedding, sex_embedding], dim=1)  # (batch, 12 or clinical_dim)
            
            # Pad to clinical_dim if needed
            if clinical_embedding.size(1) < self.clinical_dim:
                padding = torch.zeros(batch_size, self.clinical_dim - clinical_embedding.size(1), device=x.device)
                clinical_embedding = torch.cat([clinical_embedding, padding], dim=1)
            
            clinical_embedding = self.clinical_bn(clinical_embedding)
            clinical_embedding = self.clinical_relu(clinical_embedding)
        else:
            # Use zeros if not provided
            clinical_embedding = torch.zeros(batch_size, self.clinical_dim, device=x.device)
        
        # Comprehensive feature branch
        # If comprehensive_feature_proj is None (ablation mode), skip this branch entirely
        if self.comprehensive_feature_proj is not None:
            if comprehensive_features is not None:
                feature_embedding = self.comprehensive_feature_proj(comprehensive_features)
            else:
                # Use zeros if not provided
                feature_embedding = torch.zeros(batch_size, self.feature_embedding_dim, device=x.device)
        else:
            # Ablation mode: no feature embedding
            feature_embedding = None
        
        # Apply gates if enabled (Valve only)
        if self.use_gates:
            ecg_embedding = ecg_embedding * torch.sigmoid(self.ecg_gate)
            if feature_embedding is not None:
                feature_embedding = feature_embedding * torch.sigmoid(self.feature_gate)
            clinical_embedding = clinical_embedding * torch.sigmoid(self.clinical_gate)
        
        # Fusion
        if feature_embedding is not None:
            combined = torch.cat([ecg_embedding, clinical_embedding, feature_embedding], dim=1)
        else:
            # Ablation mode: ECG + clinical only
            combined = torch.cat([ecg_embedding, clinical_embedding], dim=1)
        logits = self.fusion_mlp(combined)
        
        return logits
    
    def get_embedding(
        self,
        x: torch.Tensor,
        age: Optional[torch.Tensor] = None,
        sex: Optional[torch.Tensor] = None,
        comprehensive_features: Optional[torch.Tensor] = None,
        quality_signals: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Get combined embedding (before final classifier)."""
        batch_size = x.size(0)
        ecg_embedding = self.ecg_branch.get_embedding(x)
        
        if age is not None and sex is not None:
            age_embedding = self.age_proj(age)
            sex_embedding = self.sex_proj(sex)
            
            if quality_signals is not None and self.quality_proj is not None:
                quality_embedding = self.quality_proj(quality_signals)
                clinical_embedding = torch.cat([age_embedding, sex_embedding, quality_embedding], dim=1)
            else:
                clinical_embedding = torch.cat([age_embedding, sex_embedding], dim=1)
            
            if clinical_embedding.size(1) < self.clinical_dim:
                padding = torch.zeros(batch_size, self.clinical_dim - clinical_embedding.size(1), device=x.device)
                clinical_embedding = torch.cat([clinical_embedding, padding], dim=1)
            
            clinical_embedding = self.clinical_bn(clinical_embedding)
            clinical_embedding = self.clinical_relu(clinical_embedding)
        else:
            clinical_embedding = torch.zeros(batch_size, self.clinical_dim, device=x.device)
        
        # Handle ablation mode (no comprehensive features)
        if self.comprehensive_feature_proj is not None:
            if comprehensive_features is not None:
                feature_embedding = self.comprehensive_feature_proj(comprehensive_features)
            else:
                feature_embedding = torch.zeros(batch_size, self.feature_embedding_dim, device=x.device)
        else:
            feature_embedding = None
        
        if self.use_gates:
            ecg_embedding = ecg_embedding * torch.sigmoid(self.ecg_gate)
            if feature_embedding is not None:
                feature_embedding = feature_embedding * torch.sigmoid(self.feature_gate)
            clinical_embedding = clinical_embedding * torch.sigmoid(self.clinical_gate)
        
        if feature_embedding is not None:
            return torch.cat([ecg_embedding, clinical_embedding, feature_embedding], dim=1)
        else:
            return torch.cat([ecg_embedding, clinical_embedding], dim=1)
