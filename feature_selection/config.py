"""
Central configuration for the Feature Selection Pipeline.
Paths, constants, and thresholds for Phases 1-18.
"""
from pathlib import Path

# Base paths
PIPELINE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PIPELINE_ROOT.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_CLINICAL_DIR = DATA_DIR / "raw" / "clinical"
RAW_ECG_MEASUREMENTS_DIR = DATA_DIR / "raw" / "ecg_measurements"
OUTPUTS_DIR = PIPELINE_ROOT / "outputs"

# Raw data files
MEDICAL_DATA_PATH = RAW_CLINICAL_DIR / "Medical_Data.xlsx"
ECG_KEY_IDENTIFIERS_PATH = RAW_CLINICAL_DIR / "ecg_key_identifiers.xlsx"
MEASUREMENTS_CSV = RAW_ECG_MEASUREMENTS_DIR / "URMC_CTS_TripledSamples_measurements.csv"
GLOBAL_MEASUREMENTS_CSV = RAW_ECG_MEASUREMENTS_DIR / "URMC_CTS_TripledSamples_globalmeasurements.csv"

# Column names (Medical Data.xlsx)
LABEL_COLUMN = "COtAFib [6945]"
OPCAB_COLUMN = "OpCAB [2120]"
OPVALVE_COLUMN = "OpValve [2129]"
DOB_COLUMN = "DOB [65]"
GENDER_COLUMN = "Gender [75]"
SURG_DT_COLUMN = "SurgDt [310]...43"  # or Procedure Date - use first found
CONCATENATED_MRN_COLUMN = "Concatenated_MRN"

# Last clinical column to keep; drop any clinical column that comes after this (in source order)
READMPRO_COLUMN = "clinical__ReadmPro [7165]"

# Identifier and name columns to remove (no EMRNs, patient/hospital names)
IDENTIFIER_OR_NAME_COLUMNS = [
    "Concatenated_MRN",
    "CTS_Number",
    "clinical__WFACIN",
    "clinical__MRN",
    "clinical__Last Name",
    "clinical__First Name",
    "clinical__MedRecN [85]",
    "clinical__PatLName [50]",
    "clinical__PatFName [55]",
]

# Prior arrhythmia columns (exclude patients if any is positive)
ARRHYTHMIA_COLUMNS = [
    "Arrhythmia [945]",
    "ArrhythAFib [971]",
    "ArrhythAtrFib [961]",
    "ArrhythAFlutter [960]",
]

# Reproducibility
RANDOM_STATE = 42

# Cohorts and views to run (set to full lists for full pipeline)
COHORTS = ["CABG", "Valve"]  # or ["Global", "CABG", "Valve"]
VIEWS = ["ECG_only"]  # or ["ECG_only", "Clinical_only", "ECG_plus_Demographic", "ECG_plus_Clinical"]

# Phase 9: Train/test split
TRAIN_FRACTION = 0.8

# Phase 5: Drop columns with too many zeros (sparse / low-information)
ZERO_FRACTION_THRESHOLD = 0.6  # drop column if fraction of zeros >= 60%

# Phase 10: Low-variance
LOW_VARIANCE_THRESHOLD = 0.995  # drop if >= 99.5% single value

# Phase 11: Correlation
CORRELATION_THRESHOLD = 0.97  # drop if |r| > 0.97

# Phase 12: Univariate / mRMR
TOP_N_MI = 300
MI_THRESHOLD = 0.001
AUC_THRESHOLD = 0.52

# Phase 13: L1 stability (and Phase 17/18 L1 models)
L1_N_SPLITS = 5
L1_N_REPEATS = 10
L1_C_CLINICAL = 1.0
L1_C_ECG = 0.25
L1_MAX_ITER = 3000  # SAGA solver; increase if ConvergenceWarning persists

# Phase 14: LightGBM
LGBM_N_SPLITS = 5
LGBM_N_REPEATS = 3
LGBM_TOP_N_FOR_PERM = 300

# Phase 15: Bootstrap
BOOTSTRAP_ITERATIONS = 100
BOOTSTRAP_CI = 0.95
ROBUSTNESS_MIN_METRICS = 3  # robust if >= 3 of 5 metrics pass

# Phase 15/16: High-Evidence (tier 1) & Consensus
# Data-driven (default): thresholds from percentiles of evidence per cohort/view
USE_DATA_DRIVEN_THRESHOLDS = True  # False = use fixed constants below
# Stricter quantiles = fewer features pass each method (tighter tier 1 / consensus)
# Percentiles when USE_DATA_DRIVEN_THRESHOLDS is True (lower is better for mRMR; higher for rest)
HE_MRMR_TOP_QUANTILE = 0.10  # meets = mrmr_rank <= quantile(mrmr_rank, this) — top 10%
HE_L1_QUANTILE = 0.90  # meets = l1_selection_freq >= quantile(., this) — top 10%
HE_LGBM_PERM_QUANTILE = 0.90
HE_MI_QUANTILE = 0.90
HE_AUC_QUANTILE = 0.90
# Tier 1 (high evidence): 1 = union (any method), 2+ = require that many methods to agree (tighter)
HIGH_EVIDENCE_MIN_METHODS = 2  # 2 = tier 1 same as consensus (≥2 methods); 3 = stricter
# Fixed thresholds when USE_DATA_DRIVEN_THRESHOLDS is False
HE_MRMR_RANK_MAX = 100  # method 1: mRMR rank ≤ this
HE_L1_FREQ_MIN = 0.6  # method 2: L1 selection frequency ≥ this
HE_LGBM_PERM_MIN = 0.001  # method 3: LightGBM permutation importance ≥ this
HE_MI_MIN = 0.01  # method 4a: univariate MI ≥ this
HE_AUC_MIN = 0.60  # method 4b: univariate AUC ≥ this
CONSENSUS_MIN_METHODS = 2  # is_consensus if n_methods_supported ≥ this
MIN_CLINICAL_FEATURES = 5  # fallback min for clinical-only views
MAX_HIGH_EVIDENCE = 50  # cap for .txt list used by Phase 17/18 (CSV has all qualifying)
MAX_CONSENSUS = 30  # cap for .txt list (CSV has all qualifying)

# Phase 17: Nested CV
OUTER_CV_FOLDS = 5
INNER_CV_FOLDS = 2

# Phase 18: Final model
L1_C_GRID = [0.01, 0.1, 0.5, 1.0, 10.0]
