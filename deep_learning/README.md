# POAF Deep Learning Pipeline

Complete deep learning pipeline for predicting Post-Operative Atrial Fibrillation (POAF) from pre-operative 12-lead ECG waveforms extracted from Philips XML files.

## Architecture

- **CNN Frontend**: 1D convolutional layers with residual blocks for local feature extraction
- **Transformer Encoder**: Multi-head self-attention for long-range temporal dependencies
- **Classifier Head**: Fully connected layers for binary classification

## Features

- ✅ Parse Philips XML ECG files into numpy arrays
- ✅ Signal preprocessing (normalization, filtering)
- ✅ PyTorch Dataset and DataLoader with data augmentation
- ✅ CNN-Transformer hybrid model
- ✅ Training with AdamW optimizer and cosine LR scheduling
- ✅ Early stopping and model checkpointing
- ✅ Comprehensive evaluation metrics (AUC, accuracy, sensitivity, specificity)
- ✅ ROC and PR curve plotting
- ✅ Stratified k-fold cross-validation
- ✅ Inference script for new predictions

## Installation

```bash
cd poaf_dl
pip install -r requirements.txt
```

## Directory Structure

```
poaf_dl/
├── data/
│   └── xml/              # Raw XML ECG files
├── src/
│   ├── xml_parser.py     # Parse Philips XML → numpy
│   ├── preprocessing.py # Normalization, filtering
│   ├── dataset.py        # PyTorch Dataset + DataLoader
│   ├── model/
│   │   ├── cnn_frontend.py
│   │   ├── transformer_encoder.py
│   │   └── cnn_transformer.py
│   ├── training/
│   │   ├── train.py      # Training loop
│   │   ├── optimizer.py  # Optimizer + scheduler
│   │   ├── metrics.py    # Evaluation metrics
│   │   └── crossval.py   # K-fold cross-validation
│   └── inference.py      # Inference script
├── output/
│   ├── models/           # Model checkpoints
│   ├── logs/             # Training logs
│   └── metrics/          # ROC/PR curves, metrics
└── notebooks/
    └── explore.ipynb     # EDA notebook
```

## Usage

### 1. Prepare Data

Create a CSV file with XML paths and labels:

```python
import pandas as pd

# Example: Create labels.csv
df = pd.DataFrame({
    'xml_path': ['path/to/file1.xml', 'path/to/file2.xml', ...],
    'label': [0, 1, 0, ...]  # 0 = no POAF, 1 = POAF
})
df.to_csv('data/labels.csv', index=False)
```

### 2. Train Model

```python
from src.dataset import create_dataloaders
from src.model.cnn_transformer import CNNTransformer
from src.training.train import train_model
import pandas as pd

# Load data
df = pd.read_csv('data/labels.csv')
xml_paths = df['xml_path'].tolist()
labels = df['label'].tolist()

# Create dataloaders
train_loader, val_loader, test_loader = create_dataloaders(
    xml_paths=xml_paths,
    labels=labels,
    xml_dir='data/xml',
    batch_size=32
)

# Create model
model = CNNTransformer(
    in_channels=12,
    cnn_base_channels=64,
    transformer_d_model=512,
    transformer_nhead=8,
    transformer_num_layers=4
)

# Train
history = train_model(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    num_epochs=100,
    lr=1e-4,
    save_dir='output/models'
)
```

### 3. Cross-Validation

```python
from src.training.crossval import stratified_kfold_cv

cv_results = stratified_kfold_cv(
    xml_paths=xml_paths,
    labels=labels,
    n_splits=5,
    batch_size=32,
    num_epochs=100,
    xml_dir='data/xml',
    output_dir='output'
)
```

### 4. Inference

```python
from src.inference import POAFPredictor

# Initialize predictor
predictor = POAFPredictor('output/models/best_model.pt')

# Predict single file
result = predictor.predict_single('data/xml/ecg1.xml')
print(f"Probability: {result['probability']:.4f}")
print(f"Prediction: {result['prediction']}")

# Predict batch
results_df = predictor.predict_batch(['file1.xml', 'file2.xml', ...])
```

Or from command line:

```bash
python -m src.inference --model_path output/models/best_model.pt --xml_dir data/xml --output predictions.csv
```

## Model Architecture

1. **CNN Frontend**: 
   - Input: (batch, 12, 5000)
   - Multiple 1D conv layers with residual blocks
   - Output: (batch, 512, ~300)

2. **Transformer Encoder**:
   - Input: (batch, ~300, 512)
   - 4 transformer encoder layers with 8 attention heads
   - Output: (batch, ~300, 512)

3. **Classifier**:
   - Mean pooling over sequence
   - Fully connected layers: 512 → 256 → 128 → 1
   - Sigmoid activation for binary classification

## Hyperparameters

- Learning rate: 1e-4
- Optimizer: AdamW
- Scheduler: CosineAnnealingWarmRestarts
- Loss: BCEWithLogitsLoss with class weighting
- Early stopping patience: 10 epochs
- Batch size: 32
- Target ECG length: 5000 samples

## Evaluation Metrics

- AUC-ROC
- AUC-PR
- Accuracy
- Sensitivity (Recall)
- Specificity
- Precision
- F1 Score

## Notes

- ECG signals are normalized per lead using z-score normalization
- Optional bandpass filtering (0.5-40 Hz)
- Data augmentation: Gaussian noise and amplitude scaling (training only)
- Model checkpoints saved automatically during training
- ROC and PR curves saved to `output/metrics/`

## Citation

If you use this code, please cite:

```
POAF Deep Learning Pipeline
Post-Operative Atrial Fibrillation Prediction from Pre-Operative ECG
```

