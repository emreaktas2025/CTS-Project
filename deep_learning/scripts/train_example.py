"""
Example training script for POAF prediction.

This script demonstrates how to train the CNN-Transformer model.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pandas as pd
import torch
from src.dataset import create_dataloaders
from src.model.cnn_transformer import CNNTransformer
from src.training.train import train_model
from src.training.metrics import evaluate_model, plot_roc_curve, plot_pr_curve

# Configuration
DATA_DIR = "data"
LABELS_CSV = os.path.join(DATA_DIR, "labels.csv")
XML_DIR = os.path.join(DATA_DIR, "xml")
OUTPUT_DIR = "output"
BATCH_SIZE = 32
NUM_EPOCHS = 100
LEARNING_RATE = 1e-4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def main():
    print("="*60)
    print("POAF Deep Learning Training")
    print("="*60)
    
    # Load labels
    print(f"\nLoading labels from {LABELS_CSV}")
    df = pd.read_csv(LABELS_CSV)
    xml_paths = df['xml_path'].tolist()
    labels = df['label'].tolist()
    
    print(f"Total samples: {len(xml_paths)}")
    print(f"Label distribution: {pd.Series(labels).value_counts().to_dict()}")
    
    # Create dataloaders
    print("\nCreating dataloaders...")
    train_loader, val_loader, test_loader = create_dataloaders(
        xml_paths=xml_paths,
        labels=labels,
        xml_dir=XML_DIR,
        batch_size=BATCH_SIZE,
        train_ratio=0.7,
        val_ratio=0.15,
        test_ratio=0.15,
        normalize=True,
        apply_filter=True,
        augment_train=True
    )
    
    # Create model
    print("\nInitializing model...")
    model = CNNTransformer(
        in_channels=12,
        cnn_base_channels=64,
        cnn_kernel_size=15,
        transformer_d_model=512,
        transformer_nhead=8,
        transformer_num_layers=4,
        transformer_dim_feedforward=2048,
        dropout=0.1,
        target_length=5000
    )
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    # Train
    print(f"\nTraining on device: {DEVICE}")
    print(f"Batch size: {BATCH_SIZE}, Epochs: {NUM_EPOCHS}, LR: {LEARNING_RATE}")
    
    history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=NUM_EPOCHS,
        lr=LEARNING_RATE,
        weight_decay=1e-5,
        device=DEVICE,
        save_dir=os.path.join(OUTPUT_DIR, "models"),
        early_stopping_patience=10
    )
    
    # Evaluate on test set
    print("\n" + "="*60)
    print("Evaluating on test set...")
    print("="*60)
    
    test_metrics, y_true, y_pred, y_proba = evaluate_model(
        model, test_loader, DEVICE
    )
    
    print("\nTest Set Metrics:")
    for key, value in test_metrics.items():
        print(f"  {key}: {value:.4f}")
    
    # Plot curves
    metrics_dir = os.path.join(OUTPUT_DIR, "metrics")
    os.makedirs(metrics_dir, exist_ok=True)
    
    plot_roc_curve(
        y_true, y_proba,
        save_path=os.path.join(metrics_dir, "test_roc_curve.png"),
        title="Test Set ROC Curve"
    )
    
    plot_pr_curve(
        y_true, y_proba,
        save_path=os.path.join(metrics_dir, "test_pr_curve.png"),
        title="Test Set PR Curve"
    )
    
    print(f"\nPlots saved to {metrics_dir}")
    print("\nTraining complete!")

if __name__ == "__main__":
    main()

