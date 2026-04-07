# CTS-Project: Predicting Post-Operative Atrial Fibrillation

Predicting Post-Operative Atrial Fibrillation (POAF) from pre-operative ECG waveforms and clinical data in cardiac surgery patients.

## Project Structure

```
CTS-Project/
├── data/                       # All data (gitignored — see Data Setup)
│   ├── raw/
│   │   ├── clinical/           # XLSX clinical files
│   │   ├── ecg_xml/            # Deidentified + full XML ECG files
│   │   └── ecg_measurements/   # Extracted ECG measurement CSVs
│   ├── external/               # Public datasets (PTB-XL)
│   ├── processed/              # Derived datasets (labels, cohorts)
│   └── archive/                # Zip archives, utilities
│
├── models/                     # Pre-trained model artifacts (gitignored)
│
├── feature_selection/          # 18-phase feature selection pipeline
├── deep_learning/              # CNN-Transformer ECG model
├── isce/                       # ISCE ensemble pipeline
├── smart_ecg/                  # Smart ECG feature analysis
├── dxl/                        # DXL interpretability analysis
├── analysis/                   # Statistical analysis & poster figures
│   ├── statistical/
│   └── poster/
└── .gitignore
```

## Modules

| Module | Description |
|--------|-------------|
| **feature_selection** | 18-phase systematic feature selection (univariate, correlation, L1 stability, LightGBM, bootstrap, consensus) |
| **deep_learning** | CNN-Transformer hybrid model trained on 12-lead ECG median beats |
| **isce** | Iterative Sequence Classification Ensemble with multi-phase training |
| **smart_ecg** | Smart ECG algorithm feature extraction and ML baselines |
| **dxl** | Philips DXL-derived ECG feature analysis with ML baselines |
| **analysis** | Statistical tests (DeLong) and research poster figure generation |

## Data Setup

Data files are not tracked in this repository (too large for GitHub). To set up:

1. Place clinical XLSX files in `data/raw/clinical/`
2. Place deidentified XML ECG files in `data/raw/ecg_xml/deidentified/`
3. Place ECG measurement CSVs in `data/raw/ecg_measurements/`
4. Place PTB-XL dataset in `data/external/ptb-xl-1.0.3/`
5. Place processed label files in `data/processed/`

## Requirements

- Python 3.9+
- PyTorch (for deep_learning and isce modules)
- scikit-learn, LightGBM, XGBoost
- pandas, numpy

Each module has its own `requirements.txt`.
