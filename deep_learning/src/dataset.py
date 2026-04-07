"""
PyTorch Dataset and DataLoader for ECG data.
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from typing import List, Tuple, Optional, Callable, Dict
import pandas as pd
import logging
from sklearn.model_selection import StratifiedShuffleSplit

try:
    from .xml_parser import parse_philips_xml, load_median_beat_from_xml
    from .preprocessing import (
        preprocess_ecg, preprocess_ecg_enhanced, add_gaussian_noise, scale_signal,
        z_score_normalize, apply_atrial_lead_emphasis
    )
    from .peak_detection import detect_r_peaks
    from .beat_utils import align_median_beat, find_r_peak_index
    from .pwave_features import extract_pwave_feature_vector
    from .fiducial_features import extract_fiducial_feature_vector
    from .comprehensive_features import extract_comprehensive_feature_vector
except ImportError:
    from xml_parser import parse_philips_xml, load_median_beat_from_xml
    from preprocessing import (
        preprocess_ecg, preprocess_ecg_enhanced, add_gaussian_noise, scale_signal,
        z_score_normalize, apply_atrial_lead_emphasis
    )
    from peak_detection import detect_r_peaks
    from beat_utils import align_median_beat, find_r_peak_index
    from pwave_features import extract_pwave_feature_vector
    from fiducial_features import extract_fiducial_feature_vector
    from comprehensive_features import extract_comprehensive_feature_vector

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ECGDataset(Dataset):
    """
    Dataset for ECG waveforms and labels.
    
    Now uses true waveform length from XML; if target_length is not None,
    it will center-crop or zero-pad to that length.
    
    Supports multi-window extraction: when use_windows=True, each ECG is split
    into overlapping windows, effectively increasing dataset size.
    
    Args:
        xml_paths: List of paths to XML files
        labels: List of labels (0 or 1) corresponding to xml_paths
        xml_dir: Base directory for XML files (optional, for relative paths)
        target_length: Target length for each lead (None = use full length)
        normalize: Whether to normalize signals
        apply_filter: Whether to apply bandpass filter
        augment: Whether to apply data augmentation during training
        sampling_rate: Sampling rate in Hz
        use_windows: Whether to extract multiple windows from each ECG
        window_size: Size of each window (only used if use_windows=True)
        window_stride: Stride between windows (only used if use_windows=True)
    """
    
    def __init__(
        self,
        xml_paths: List[str],
        labels: List[int],
        xml_dir: Optional[str] = None,
        target_length: Optional[int] = None,
        normalize: bool = True,
        apply_filter: bool = True,
        augment: bool = False,
        sampling_rate: float = 500.0,
        use_windows: bool = True,
        window_size: int = 400,
        window_stride: int = 100,
        use_enhanced_preprocessing: bool = True,
        use_beat_features: bool = False,
        use_beat_windows: bool = False,
        beat_window_size: int = 600,
        beat_preload: bool = False
    ):
        self.xml_paths = xml_paths
        self.labels = np.array(labels, dtype=np.int64)
        self.xml_dir = xml_dir
        self.target_length = target_length  # None = use full length
        self.normalize = normalize
        self.apply_filter = apply_filter
        self.augment = augment
        self.sampling_rate = sampling_rate
        self.use_windows = use_windows
        self.window_size = window_size
        self.window_stride = window_stride
        self.use_enhanced_preprocessing = use_enhanced_preprocessing
        self.use_beat_features = use_beat_features
        self.use_beat_windows = use_beat_windows
        self.beat_window_size = beat_window_size
        self.beat_preload = beat_preload
        
        # Validate inputs
        assert len(xml_paths) == len(labels), "xml_paths and labels must have same length"
        
        if use_beat_windows:
            # Beat-centered windows mode
            assert not use_windows, "Cannot use both use_windows and use_beat_windows"
            self._build_beat_windows(xml_paths, labels)
        elif use_windows:
            assert target_length is not None, "target_length must be set when use_windows=True"
            assert window_size <= target_length, f"window_size ({window_size}) must be <= target_length ({target_length})"
            assert window_stride > 0, "window_stride must be > 0"
            
            # Precompute window index mapping: (file_idx, window_start_idx)
            # This allows __getitem__ to efficiently map window index to (file, window_start)
            self.window_indices = []
            self.window_labels = []
            
            effective_length = target_length  # After padding/cropping, all ECGs are this length
            
            for file_idx in range(len(xml_paths)):
                # Calculate number of windows for this ECG
                num_windows = ((effective_length - window_size) // window_stride) + 1
                
                # Create window indices for this file
                for win_idx in range(num_windows):
                    window_start = win_idx * window_stride
                    self.window_indices.append((file_idx, window_start))
                    self.window_labels.append(self.labels[file_idx])
            
            self.window_labels = np.array(self.window_labels, dtype=np.int64)
            
            logger.info(f"Created ECGDataset with {len(xml_paths)} ECGs")
            logger.info(f"  Extracted {len(self.window_indices)} windows (window_size={window_size}, stride={window_stride})")
            logger.info(f"  Average windows per ECG: {len(self.window_indices) / len(xml_paths):.2f}")
            logger.info(f"  Window label distribution: {np.bincount(self.window_labels)}")
        else:
            self.window_indices = None
            self.window_labels = None
            logger.info(f"Created ECGDataset with {len(xml_paths)} samples")
            logger.info(f"Label distribution: {np.bincount(self.labels)}")
    
    def _build_beat_windows(self, xml_paths: List[str], labels: List[int]):
        """
        Build beat-centered windows by detecting R-peaks for each ECG.
        
        Creates a list of (patient_idx, beat_idx) tuples.
        
        WARNING: beat_preload=True will load ALL ECGs into memory and can cause
        severe memory issues (>90GB) with large datasets. Only use for small datasets.
        """
        self.window_indices = []  # List of (patient_idx, r_peak_idx)
        self.window_labels = []
        self.beat_cache = {}  # Cache preprocessed ECGs and R-peaks
        
        if self.beat_preload:
            logger.warning(
                "⚠️  WARNING: beat_preload=True is enabled. This will load ALL ECGs into memory. "
                "For large datasets, this can consume >90GB RAM. Consider disabling it."
            )
            estimated_memory_mb = len(xml_paths) * 0.5  # Rough estimate: 0.5MB per ECG
            if estimated_memory_mb > 1000:
                logger.warning(
                    f"⚠️  Estimated memory usage: {estimated_memory_mb:.1f} MB. "
                    "This may cause system slowdown or crashes!"
                )
        
        logger.info("Building beat-centered windows...")
        
        for patient_idx in range(len(xml_paths)):
            xml_path = xml_paths[patient_idx]
            
            # Handle relative paths
            if self.xml_dir and not os.path.isabs(xml_path):
                full_path = os.path.join(self.xml_dir, xml_path)
            else:
                full_path = xml_path
            
            try:
                # Parse and preprocess ECG
                ecg, metadata = parse_philips_xml(full_path)  # (12, n_samples)
                
                # Preprocess
                if self.use_enhanced_preprocessing:
                    ecg = preprocess_ecg_enhanced(
                        ecg,
                        normalize=self.normalize,
                        apply_filter=self.apply_filter,
                        remove_baseline=True,
                        emphasize_atrial_leads=True,
                        mask_noisy=True,
                        sampling_rate=self.sampling_rate
                    )
                else:
                    ecg = preprocess_ecg(
                        ecg,
                        normalize=self.normalize,
                        apply_filter=self.apply_filter,
                        remove_baseline=True,
                        sampling_rate=self.sampling_rate
                    )
                
                # Detect R-peaks
                r_peaks = detect_r_peaks(ecg, sampling_rate=self.sampling_rate)
                
                if len(r_peaks) < 1:
                    logger.warning(f"No R-peaks detected for {xml_path}. Skipping.")
                    continue
                
                # Cache preprocessed ECG and R-peaks if preload is enabled
                # WARNING: This can consume massive amounts of memory!
                if self.beat_preload:
                    self.beat_cache[patient_idx] = {
                        'ecg': ecg,
                        'r_peaks': r_peaks
                    }
                
                # Extract beat windows centered on each R-peak
                # Window: R - 200ms to R + 400ms (600 samples at 500Hz)
                window_before = int(0.2 * self.sampling_rate)  # 200ms before R
                window_after = self.beat_window_size - window_before  # Rest after R
                
                for r_peak in r_peaks:
                    window_start = r_peak - window_before
                    window_end = r_peak + window_after
                    
                    # Check if window is valid (not too much padding needed)
                    if window_start < 0 or window_end > ecg.shape[1]:
                        # Window crosses boundaries - will pad later
                        pass
                    
                    # Only include beats with reasonable signal quality
                    # (basic check: ensure we have enough signal)
                    if window_start >= -window_before and window_end <= ecg.shape[1] + window_after:
                        self.window_indices.append((patient_idx, r_peak))
                        self.window_labels.append(labels[patient_idx])
                
            except Exception as e:
                logger.warning(f"Error processing {xml_path}: {e}. Skipping.")
                continue
        
        self.window_labels = np.array(self.window_labels, dtype=np.int64)
        
        logger.info(f"Created beat-centered windows:")
        logger.info(f"  Total windows: {len(self.window_indices)}")
        logger.info(f"  Average windows per ECG: {len(self.window_indices) / len(xml_paths):.2f}")
        logger.info(f"  Window label distribution: {np.bincount(self.window_labels)}")
    
    def _pad_or_crop(self, ecg: np.ndarray) -> np.ndarray:
        """
        ecg: (12, n_samples). If target_length is set,
        center-crop or zero-pad to (12, target_length).
        """
        if self.target_length is None:
            return ecg
        
        n_leads, n_samples = ecg.shape
        T = self.target_length
        out = np.zeros((n_leads, T), dtype=ecg.dtype)
        
        if n_samples >= T:
            start = (n_samples - T) // 2
            out[:] = ecg[:, start:start + T]
        else:
            start = (T - n_samples) // 2
            out[:, start:start + n_samples] = ecg
        
        return out
    
    def __len__(self) -> int:
        if self.use_beat_windows or self.use_windows:
            return len(self.window_indices)
        else:
            return len(self.xml_paths)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get a single sample (or window if use_windows=True or use_beat_windows=True).
        
        Returns:
            Tuple of (ecg_tensor, label_tensor)
            ecg_tensor: Shape (12, window_size) if use_windows=True, 
                       (12, beat_window_size) if use_beat_windows=True,
                       else (12, target_length) or (12, n_samples) if target_length is None
            label_tensor: Shape (1,)
        """
        if self.use_beat_windows:
            # Beat-centered window mode
            patient_idx, r_peak = self.window_indices[idx]
            label = self.window_labels[idx]
            
            # Load from cache if available
            if self.beat_preload and patient_idx in self.beat_cache:
                ecg = self.beat_cache[patient_idx]['ecg']
            else:
                # Load and preprocess on-the-fly
                xml_path = self.xml_paths[patient_idx]
                if self.xml_dir and not os.path.isabs(xml_path):
                    xml_path = os.path.join(self.xml_dir, xml_path)
                
                try:
                    ecg, _ = parse_philips_xml(xml_path)
                    if self.use_enhanced_preprocessing:
                        ecg = preprocess_ecg_enhanced(
                            ecg,
                            normalize=self.normalize,
                            apply_filter=self.apply_filter,
                            remove_baseline=True,
                            emphasize_atrial_leads=True,
                            mask_noisy=True,
                            sampling_rate=self.sampling_rate
                        )
                    else:
                        ecg = preprocess_ecg(
                            ecg,
                            normalize=self.normalize,
                            apply_filter=self.apply_filter,
                            remove_baseline=True,
                            sampling_rate=self.sampling_rate
                        )
                except Exception as e:
                    logger.warning(f"Error loading {xml_path}: {e}")
                    ecg = np.zeros((12, self.beat_window_size), dtype=np.float32)
            
            # Extract beat-centered window
            window_before = int(0.2 * self.sampling_rate)  # 200ms before R
            window_after = self.beat_window_size - window_before
            window_start = r_peak - window_before
            window_end = r_peak + window_after
            
            # Extract window with padding if needed
            ecg_window = np.zeros((12, self.beat_window_size), dtype=ecg.dtype)
            ecg_start = max(0, window_start)
            ecg_end = min(ecg.shape[1], window_end)
            win_start = max(0, -window_start)
            win_end = win_start + (ecg_end - ecg_start)
            
            if ecg_start < ecg_end:
                ecg_window[:, win_start:win_end] = ecg[:, ecg_start:ecg_end]
            
            ecg = ecg_window
            
        elif self.use_windows:
            # Map window index to (file_idx, window_start)
            file_idx, window_start = self.window_indices[idx]
            label = self.window_labels[idx]
        else:
            # Original behavior: direct file index
            file_idx = idx
            window_start = None
            label = self.labels[idx]
        
        # For non-beat-window modes, load ECG normally
        if not self.use_beat_windows:
            xml_path = self.xml_paths[file_idx]
            
            # Handle relative paths
            if self.xml_dir and not os.path.isabs(xml_path):
                xml_path = os.path.join(self.xml_dir, xml_path)
            
            # Parse XML (returns variable length)
            try:
                ecg, metadata = parse_philips_xml(xml_path)  # (12, n_samples)
            except Exception as e:
                logger.warning(f"Error parsing {xml_path}: {e}. Using zero array.")
                ecg = np.zeros((12, 1), dtype=np.float32)
            
            # Pad or crop to target_length if specified
            ecg = self._pad_or_crop(ecg)
            
            # Preprocess (filter + normalize + optional enhancements)
            if self.use_enhanced_preprocessing:
                ecg = preprocess_ecg_enhanced(
                    ecg,
                    normalize=self.normalize,
                    apply_filter=self.apply_filter,
                    remove_baseline=True,
                    emphasize_atrial_leads=True,
                    mask_noisy=True,
                    sampling_rate=self.sampling_rate
                )
            else:
                ecg = preprocess_ecg(
                    ecg,
                    normalize=self.normalize,
                    apply_filter=self.apply_filter,
                    remove_baseline=True,
                    sampling_rate=self.sampling_rate
                )
            
            # Extract window if use_windows=True
            if self.use_windows:
                window_end = window_start + self.window_size
                ecg_window = ecg[:, window_start:window_end]
                
                # Pad if window is shorter (shouldn't happen with proper target_length, but safety check)
                if ecg_window.shape[1] < self.window_size:
                    padding = np.zeros((12, self.window_size - ecg_window.shape[1]), dtype=ecg_window.dtype)
                    ecg_window = np.concatenate([ecg_window, padding], axis=1)
                
                ecg = ecg_window
        
        # Data augmentation (only during training, applied per window independently)
        # Use smaller noise/std for beat windows to preserve P-wave morphology
        if self.augment:
            noise_std = 0.01 if self.use_beat_windows else 0.02
            if np.random.rand() < 0.5:
                ecg = add_gaussian_noise(ecg, std=noise_std)
            if np.random.rand() < 0.5:
                ecg = scale_signal(ecg, scale_range=(0.98, 1.02))
        
        # Convert to torch tensor
        ecg_tensor = torch.from_numpy(ecg).float()
        label_tensor = torch.tensor(label, dtype=torch.float32)
        
        return ecg_tensor, label_tensor


def create_dataloaders(
    xml_paths: List[str],
    labels: List[int],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    batch_size: int = 32,
    num_workers: int = 4,
    xml_dir: Optional[str] = None,
    target_length: Optional[int] = None,
    normalize: bool = True,
    apply_filter: bool = True,
    augment_train: bool = True,
    sampling_rate: float = 500.0,
    random_seed: int = 42,
    use_windows: bool = True,
    window_size: int = 600,
    window_stride: int = 200
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, validation, and test dataloaders with STRATIFIED splitting.
    
    Args:
        xml_paths: List of XML file paths
        labels: List of labels
        train_ratio: Ratio of training data
        val_ratio: Ratio of validation data
        test_ratio: Ratio of test data (should sum to 1.0 with train_ratio and val_ratio)
        batch_size: Batch size
        num_workers: Number of worker processes
        xml_dir: Base directory for XML files
        target_length: Target length for each lead (None = use full length)
        normalize: Whether to normalize
        apply_filter: Whether to apply filter
        augment_train: Whether to augment training data
        sampling_rate: Sampling rate
        random_seed: Random seed for reproducibility
        use_windows: Whether to extract multiple windows from each ECG
        window_size: Size of each window (only used if use_windows=True)
        window_stride: Stride between windows (only used if use_windows=True)
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "Ratios must sum to 1.0"
    
    labels_arr = np.array(labels, dtype=np.int64)
    n_total = len(xml_paths)
    
    # First split: train vs (val+test)
    sss1 = StratifiedShuffleSplit(
        n_splits=1,
        test_size=val_ratio + test_ratio,
        random_state=random_seed,
    )
    train_idx, temp_idx = next(sss1.split(np.zeros(n_total), labels_arr))
    
    # Second split: val vs test from temp
    temp_labels = labels_arr[temp_idx]
    test_frac = test_ratio / (val_ratio + test_ratio)
    sss2 = StratifiedShuffleSplit(
        n_splits=1,
        test_size=test_frac,
        random_state=random_seed + 1,
    )
    val_rel_idx, test_rel_idx = next(sss2.split(np.zeros(len(temp_idx)), temp_labels))
    val_idx = temp_idx[val_rel_idx]
    test_idx = temp_idx[test_rel_idx]
    
    def subset(idx_array):
        return [xml_paths[i] for i in idx_array], [labels[i] for i in idx_array]
    
    train_paths, train_labels = subset(train_idx)
    val_paths, val_labels = subset(val_idx)
    test_paths, test_labels = subset(test_idx)
    
    # Create datasets
    train_dataset = ECGDataset(
        xml_paths=train_paths,
        labels=train_labels,
        xml_dir=xml_dir,
        target_length=target_length,
        normalize=normalize,
        apply_filter=apply_filter,
        augment=augment_train,
        sampling_rate=sampling_rate,
        use_windows=use_windows,
        window_size=window_size,
        window_stride=window_stride,
    )
    
    val_dataset = ECGDataset(
        xml_paths=val_paths,
        labels=val_labels,
        xml_dir=xml_dir,
        target_length=target_length,
        normalize=normalize,
        apply_filter=apply_filter,
        augment=False,
        sampling_rate=sampling_rate,
        use_windows=use_windows,
        window_size=window_size,
        window_stride=window_stride,
    )
    
    test_dataset = ECGDataset(
        xml_paths=test_paths,
        labels=test_labels,
        xml_dir=xml_dir,
        target_length=target_length,
        normalize=normalize,
        apply_filter=apply_filter,
        augment=False,
        sampling_rate=sampling_rate,
        use_windows=use_windows,
        window_size=window_size,
        window_stride=window_stride,
    )
    
    # Create dataloaders with WeightedRandomSampler for class imbalance
    # When use_windows=True, we need to use window labels, not original file labels
    if use_windows:
        train_labels_arr = train_dataset.window_labels
    else:
        train_labels_arr = np.array(train_labels, dtype=np.int64)
    
    class_sample_counts = np.bincount(train_labels_arr)
    if len(class_sample_counts) == 2 and class_sample_counts[1] > 0:
        # Calculate weights: inverse of class frequency
        class_weights = 1.0 / class_sample_counts.astype(np.float32)
        # Assign weight to each sample (window if use_windows=True)
        sample_weights = class_weights[train_labels_arr]
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True
        )
        logger.info(f"Using WeightedRandomSampler: class_weights={class_weights}, "
                   f"class_counts={class_sample_counts}")
    else:
        sampler = None
        logger.info("Not using WeightedRandomSampler (insufficient class diversity)")
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=(sampler is None),  # Only shuffle if not using sampler
        num_workers=num_workers,
        pin_memory=True,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    # Log dataset statistics
    if use_windows:
        train_ecgs = len(train_paths)
        train_windows = len(train_dataset)
        val_ecgs = len(val_paths)
        val_windows = len(val_dataset)
        test_ecgs = len(test_paths)
        test_windows = len(test_dataset)
        logger.info(
            f"Dataloaders created:\n"
            f"  Train: {train_ecgs} ECGs → {train_windows} windows ({train_windows/train_ecgs:.2f} windows/ECG)\n"
            f"  Val: {val_ecgs} ECGs → {val_windows} windows ({val_windows/val_ecgs:.2f} windows/ECG)\n"
            f"  Test: {test_ecgs} ECGs → {test_windows} windows ({test_windows/test_ecgs:.2f} windows/ECG)"
        )
    else:
        logger.info(
            f"Dataloaders created: train={len(train_dataset)}, val={len(val_dataset)}, test={len(test_dataset)}"
        )
    
    return train_loader, val_loader, test_loader


class MedianBeatECGDataset(Dataset):
    """
    Dataset for median-beat ECG waveforms (one beat per ECG).
    
    Each ECG is represented by a single R-aligned median beat window.
    This is suitable for POAF prediction where P-wave morphology is key.
    
    Args:
        xml_paths: List of paths to XML files
        labels: List of labels (0 or 1) corresponding to xml_paths
        xml_dir: Base directory for XML files (optional, for relative paths)
        pre_ms: Milliseconds before R-peak to include (default: 300ms)
        post_ms: Milliseconds after R-peak to include (default: 500ms)
        target_sampling_rate: Target sampling rate for resampling (None = use XML rate)
        normalize: Whether to normalize signals (per-lead z-score)
        emphasize_atrial_leads: Whether to emphasize leads II, aVF, V1 (default: True)
        augment: Whether to apply data augmentation during training
    """
    
    def __init__(
        self,
        xml_paths: List[str],
        labels: List[int],
        xml_dir: Optional[str] = None,
        pre_ms: float = 500.0,  # Increased to 500ms for better P-wave capture
        post_ms: float = 400.0,  # 400ms after R-peak
        target_sampling_rate: Optional[float] = None,
        normalize: bool = True,
        emphasize_atrial_leads: bool = True,
        augment: bool = False,
        use_pwave_features: bool = False,
        clinical_features: Optional[List[Dict]] = None,  # List of dicts with 'gender', 'age_at_surgery'
        use_fiducial_features: bool = True,  # Use fiducial-based features from XML
        use_comprehensive_features: bool = True  # Use comprehensive features (fiducial + cross-lead + per-lead)
    ):
        self.xml_paths = xml_paths
        self.labels = np.array(labels, dtype=np.int64)
        self.xml_dir = xml_dir
        self.pre_ms = pre_ms
        self.post_ms = post_ms
        self.target_sampling_rate = target_sampling_rate
        self.normalize = normalize
        self.emphasize_atrial_leads = emphasize_atrial_leads
        self.augment = augment
        self.use_pwave_features = use_pwave_features
        self.clinical_features = clinical_features  # List of dicts, one per sample
        self.use_fiducial_features = use_fiducial_features
        self.use_comprehensive_features = use_comprehensive_features
        self.feature_normalizer = None  # Will be set externally for normalization
        
        # Validate inputs
        assert len(xml_paths) == len(labels), "xml_paths and labels must have same length"
        if clinical_features is not None:
            assert len(clinical_features) == len(xml_paths), "clinical_features must match xml_paths length"
        
        logger.info(f"Created MedianBeatECGDataset with {len(xml_paths)} samples")
        logger.info(f"  Window: {pre_ms}ms before R + {post_ms}ms after R")
        if target_sampling_rate:
            target_length = int((pre_ms + post_ms) * target_sampling_rate / 1000.0)
            logger.info(f"  Target sampling rate: {target_sampling_rate} Hz")
            logger.info(f"  Target window length: {target_length} samples")
        logger.info(f"  Label distribution: {np.bincount(self.labels)}")
    
    def __len__(self) -> int:
        return len(self.xml_paths)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get a single median-beat sample.
        
        Returns:
            If use_pwave_features=False and no clinical features:
                Tuple of (ecg_tensor, label_tensor)
            If use_pwave_features=True:
                Tuple of (ecg_tensor, pwave_features_tensor, label_tensor)
            If clinical_features provided:
                Tuple of (ecg_tensor, clinical_features_tensor, label_tensor)
            ecg_tensor: Shape (12, T) where T is the aligned window length
            clinical_features_tensor: Shape (2,) with [gender, age_at_surgery] (normalized)
            label_tensor: Shape (1,) scalar label
        """
        xml_path = self.xml_paths[idx]
        label = self.labels[idx]
        
        # Handle relative paths for feature extraction
        full_xml_path = xml_path
        if self.xml_dir and not os.path.isabs(xml_path):
            full_xml_path = os.path.join(self.xml_dir, xml_path)
        
        # Extract comprehensive features if enabled
        comprehensive_features_tensor = None
        if self.use_comprehensive_features:
            try:
                comprehensive_features = extract_comprehensive_feature_vector(full_xml_path)
                # Apply normalization if available
                if self.feature_normalizer is not None:
                    # Normalizer expects list of arrays, returns filtered array
                    normalized = self.feature_normalizer.transform([comprehensive_features])
                    comprehensive_features = normalized[0]  # Get first (and only) sample
                comprehensive_features_tensor = torch.from_numpy(comprehensive_features).float()
            except Exception as e:
                logger.warning(f"Error extracting comprehensive features from {xml_path}: {e}")
                # Use appropriate size based on normalizer
                if self.feature_normalizer is not None:
                    n_features = self.feature_normalizer.get_n_valid_features()
                else:
                    n_features = 62
                comprehensive_features_tensor = torch.zeros(n_features, dtype=torch.float32)
        
        # Extract fiducial-based features if enabled (legacy support)
        fiducial_tensor = None
        if self.use_fiducial_features and not self.use_comprehensive_features:
            try:
                fiducial_features = extract_fiducial_feature_vector(full_xml_path)
                fiducial_tensor = torch.from_numpy(fiducial_features).float()
            except Exception as e:
                logger.warning(f"Error extracting fiducial features from {xml_path}: {e}")
                fiducial_tensor = torch.zeros(7, dtype=torch.float32)
        
        # Get clinical features if available
        # For final architecture: age (z-scored), sex (-0.5/+0.5)
        age_tensor = None
        sex_tensor = None
        
        if self.clinical_features is not None and idx < len(self.clinical_features):
            clin = self.clinical_features[idx]
            if clin is not None:
                # Handle both dict and direct access
                if isinstance(clin, dict):
                    gender = clin.get('gender', None)
                    age = clin.get('age_at_surgery', None)
                else:
                    gender = getattr(clin, 'gender', None) if hasattr(clin, 'gender') else None
                    age = getattr(clin, 'age_at_surgery', None) if hasattr(clin, 'age_at_surgery') else None
                
                # Sex: encode as -0.5/+0.5 (Female=1 → +0.5, Male=0 → -0.5)
                if pd.notna(gender) and gender is not None:
                    sex_val = float(gender)  # 0 or 1
                    sex_val = sex_val - 0.5  # Convert to -0.5/+0.5
                else:
                    sex_val = 0.0  # Default to 0 (middle)
                sex_tensor = torch.tensor([sex_val], dtype=torch.float32)
                
                # Age: z-score using training set statistics
                if pd.notna(age) and age is not None and age > 0:
                    age_val = float(age)
                    # Z-score if stats are available
                    if hasattr(self, 'age_mean') and hasattr(self, 'age_std') and self.age_std > 0:
                        age_val = (age_val - self.age_mean) / self.age_std
                    else:
                        age_val = 0.0  # Default if no stats
                else:
                    age_val = 0.0
                age_tensor = torch.tensor([age_val], dtype=torch.float32)
        
        # xml_path already handled above for feature extraction
        
        # Load median beat from XML
        try:
            beat_raw, metadata = load_median_beat_from_xml(xml_path)
            sampling_rate = metadata.get('sampling_rate', 500.0)
        except Exception as e:
            logger.warning(f"Error loading {xml_path}: {e}. Using zero array.")
            # Return zero array with appropriate shape
            if self.target_sampling_rate:
                target_length = int((self.pre_ms + self.post_ms) * self.target_sampling_rate / 1000.0)
            else:
                target_length = int((self.pre_ms + self.post_ms) * 500.0 / 1000.0)
            beat_raw = np.zeros((12, target_length), dtype=np.float32)
            sampling_rate = 500.0
        
        # Align median beat around R-peak and compute quality signals
        r_peak_fallback_used = 0.0
        try:
            # Check if R-peak detection would succeed (heuristic: try detection on Lead II)
            try:
                from ..beat_utils import find_r_peak_index
                lead_ii = beat_raw[1, :] if beat_raw.shape[0] > 1 else beat_raw[0, :]
                # Try detection - if it fails, fallback will be used
                r_idx_test = find_r_peak_index(lead_ii, sampling_rate)
                # Check if result is reasonable (not at edges)
                if r_idx_test < len(lead_ii) * 0.1 or r_idx_test > len(lead_ii) * 0.9:
                    r_peak_fallback_used = 1.0  # Edge detection suggests fallback
            except:
                r_peak_fallback_used = 1.0  # Detection failed, fallback will be used
            
            beat_aligned = align_median_beat(
                beat_raw,
                sampling_rate=sampling_rate,
                pre_ms=self.pre_ms,
                post_ms=self.post_ms,
                target_sampling_rate=self.target_sampling_rate
            )
        except Exception as e:
            logger.warning(f"Error aligning beat for {xml_path}: {e}. Using zero array.")
            r_peak_fallback_used = 1.0  # Fallback used due to error
            if self.target_sampling_rate:
                target_length = int((self.pre_ms + self.post_ms) * self.target_sampling_rate / 1000.0)
            else:
                target_length = beat_raw.shape[1] if beat_raw.shape[1] > 0 else 400
            beat_aligned = np.zeros((12, target_length), dtype=np.float32)
        
        # Compute quality signals (for Valve cohort)
        # 1. R-peak fallback used (0/1) - already computed above
        # 2. % zero padding
        total_samples = beat_aligned.size
        zero_samples = np.sum(beat_aligned == 0.0)
        zero_padding_pct = float(zero_samples / total_samples) if total_samples > 0 else 1.0
        
        # 3. Number of flat leads (leads with std < 1e-6)
        lead_stds = np.std(beat_aligned, axis=1)
        flat_leads = float(np.sum(lead_stds < 1e-6))
        
        # Quality signals tensor: [r_peak_fallback, zero_padding_pct, flat_leads]
        quality_signals = np.array([r_peak_fallback_used, zero_padding_pct, flat_leads], dtype=np.float32)
        
        # Normalize (per-lead z-score)
        if self.normalize:
            beat_aligned = z_score_normalize(beat_aligned, axis=1)
        
        # Emphasize atrial leads (II, aVF, V1)
        if self.emphasize_atrial_leads:
            beat_aligned = apply_atrial_lead_emphasis(beat_aligned, emphasis_factor=1.2)
        
        # Data augmentation (MODERATE - avoid destroying signal)
        if self.augment:
            # Gaussian noise - mild
            if np.random.rand() < 0.5:
                beat_aligned = add_gaussian_noise(beat_aligned, std=0.02)
            
            # Amplitude scaling - moderate range
            if np.random.rand() < 0.5:
                beat_aligned = scale_signal(beat_aligned, scale_range=(0.9, 1.1))
        
        # Convert to torch tensor
        ecg_tensor = torch.from_numpy(beat_aligned).float()
        label_tensor = torch.tensor(label, dtype=torch.float32)
        
        # Convert quality signals to tensor
        quality_signals_tensor = torch.from_numpy(quality_signals).float()
        
        # Return format depends on feature usage
        if self.use_comprehensive_features:
            # Final architecture: (ecg, age, sex, comprehensive_features, quality_signals, label)
            # For backward compatibility, quality_signals is optional (6th element if present)
            if age_tensor is None:
                age_tensor = torch.tensor([0.0], dtype=torch.float32)
            if sex_tensor is None:
                sex_tensor = torch.tensor([0.0], dtype=torch.float32)
            if comprehensive_features_tensor is None:
                # Use appropriate size based on normalizer
                if self.feature_normalizer is not None:
                    n_features = self.feature_normalizer.get_n_valid_features()
                else:
                    n_features = 62
                comprehensive_features_tensor = torch.zeros(n_features, dtype=torch.float32)
            # Return with quality signals as 6th element (optional, model can handle None)
            return ecg_tensor, age_tensor, sex_tensor, comprehensive_features_tensor, quality_signals_tensor, label_tensor
        elif self.use_fiducial_features:
            # Legacy format: (ecg, fiducial_features, clinical_features, label)
            # For final architecture, we'll use (ecg, age, sex, label) instead
            # But keep this for backward compatibility
            if fiducial_tensor is None:
                fiducial_tensor = torch.zeros(7, dtype=torch.float32)
            # For final architecture: return (ecg, age, sex, label)
            if age_tensor is None:
                age_tensor = torch.tensor([0.0], dtype=torch.float32)
            if sex_tensor is None:
                sex_tensor = torch.tensor([0.0], dtype=torch.float32)
            # Return both formats for compatibility
            return ecg_tensor, age_tensor, sex_tensor, label_tensor
        elif self.use_pwave_features:
            # Legacy format: (ecg, pwave_features, label)
            try:
                # Estimate R-peak position (middle of window, adjusted for pre_ms)
                if self.target_sampling_rate:
                    target_length = int((self.pre_ms + self.post_ms) * self.target_sampling_rate / 1000.0)
                    sampling_rate = self.target_sampling_rate
                else:
                    target_length = beat_aligned.shape[1]
                    sampling_rate = metadata.get('sampling_rate', 500.0)
                
                # R-peak should be at pre_ms from start
                r_peak_idx = int(self.pre_ms * sampling_rate / 1000.0)
                
                # Legacy P-wave feature extraction
                pwave_features = extract_pwave_feature_vector(
                    beat_aligned, sampling_rate, r_peak_idx=r_peak_idx
                )
                pwave_features_tensor = torch.from_numpy(pwave_features).float()
            except Exception as e:
                logger.warning(f"Error extracting P-wave features: {e}. Using zeros.")
                pwave_features_tensor = torch.zeros(7, dtype=torch.float32)
            
            return ecg_tensor, pwave_features_tensor, label_tensor
        else:
            # Default: return (ecg, label) for backward compatibility
            return ecg_tensor, label_tensor


class DualWindowECGDataset(Dataset):
    """
    Dataset for dual-window ECG representation.
    
    Extracts two separate windows from the same R-aligned median beat:
    - P-wave window: 600ms pre-R → 50ms pre-R (captures P-wave without QRS interference)
    - QRS/T window: 50ms pre-R → 400ms post-R (captures QRS and T-wave)
    
    This separates atrial (P-wave) signal from ventricular (QRS/T) signal,
    allowing the CNN to learn from each independently.
    
    Args:
        xml_paths: List of paths to XML files
        labels: List of labels (0 or 1) corresponding to xml_paths
        xml_dir: Base directory for XML files (optional, for relative paths)
        target_sampling_rate: Target sampling rate for resampling (default: 500 Hz)
        normalize: Whether to normalize signals (per-lead z-score)
        emphasize_atrial_leads: Whether to emphasize leads II, aVF, V1 (default: True)
        augment: Whether to apply data augmentation during training
        clinical_features: List of dicts with 'gender', 'age_at_surgery'
    """
    
    # Window parameters (fixed for consistency)
    P_WAVE_PRE_MS = 600.0   # Start 600ms before R-peak
    P_WAVE_POST_MS = 50.0   # End 50ms before R-peak (i.e., 50ms pre-R)
    QRST_PRE_MS = 50.0      # Start 50ms before R-peak
    QRST_POST_MS = 400.0    # End 400ms after R-peak
    
    def __init__(
        self,
        xml_paths: List[str],
        labels: List[int],
        xml_dir: Optional[str] = None,
        target_sampling_rate: float = 500.0,
        normalize: bool = True,
        emphasize_atrial_leads: bool = True,
        augment: bool = False,
        clinical_features: Optional[List[Dict]] = None
    ):
        self.xml_paths = xml_paths
        self.labels = np.array(labels, dtype=np.int64)
        self.xml_dir = xml_dir
        self.target_sampling_rate = target_sampling_rate
        self.normalize = normalize
        self.emphasize_atrial_leads = emphasize_atrial_leads
        self.augment = augment
        self.clinical_features = clinical_features
        
        # Age normalization stats (set externally from training set)
        self.age_mean = 0.0
        self.age_std = 1.0
        
        # Validate inputs
        assert len(xml_paths) == len(labels), "xml_paths and labels must have same length"
        if clinical_features is not None:
            assert len(clinical_features) == len(xml_paths), "clinical_features must match xml_paths length"
        
        # Calculate window lengths at target sampling rate
        self.p_window_length = int((self.P_WAVE_PRE_MS - self.P_WAVE_POST_MS) * target_sampling_rate / 1000.0)  # 550ms = 275 samples
        self.qrst_window_length = int((self.QRST_PRE_MS + self.QRST_POST_MS) * target_sampling_rate / 1000.0)  # 450ms = 225 samples
        
        logger.info(f"Created DualWindowECGDataset with {len(xml_paths)} samples")
        logger.info(f"  P-wave window: {self.P_WAVE_PRE_MS}ms pre-R → {self.P_WAVE_POST_MS}ms pre-R ({self.p_window_length} samples)")
        logger.info(f"  QRS/T window: {self.QRST_PRE_MS}ms pre-R → {self.QRST_POST_MS}ms post-R ({self.qrst_window_length} samples)")
        logger.info(f"  Target sampling rate: {target_sampling_rate} Hz")
        logger.info(f"  Label distribution: {np.bincount(self.labels)}")
    
    def __len__(self) -> int:
        return len(self.xml_paths)
    
    def _extract_dual_windows(
        self,
        beat_raw: np.ndarray,
        sampling_rate: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract P-wave and QRS/T windows from a median beat.
        
        Args:
            beat_raw: Raw median beat (12, L)
            sampling_rate: Original sampling rate
            
        Returns:
            Tuple of (p_wave_window, qrst_window), each normalized and resampled
        """
        from .beat_utils import find_r_peak_index
        
        n_leads, n_samples = beat_raw.shape
        
        # Find R-peak using Lead II (index 1) or fallback
        detection_lead_idx = 1  # Lead II
        lead_signal = beat_raw[detection_lead_idx, :]
        signal_std = np.std(lead_signal)
        
        # Fallback to V1 (index 6) if Lead II is too flat
        if signal_std < 1e-6 or np.max(np.abs(lead_signal)) < 1e-6:
            if n_leads > 6:
                lead_signal = beat_raw[6, :]
                detection_lead_idx = 6
        
        # Find R-peak
        try:
            r_idx = find_r_peak_index(lead_signal, sampling_rate)
        except Exception as e:
            logger.warning(f"R-peak detection failed: {e}, using argmax fallback")
            r_idx = int(np.argmax(np.abs(lead_signal)))
        
        # Calculate sample indices for each window
        # P-wave window: 600ms pre-R to 50ms pre-R
        p_start_ms = self.P_WAVE_PRE_MS
        p_end_ms = self.P_WAVE_POST_MS
        p_start_samples = int(p_start_ms * sampling_rate / 1000.0)
        p_end_samples = int(p_end_ms * sampling_rate / 1000.0)
        
        p_window_start = r_idx - p_start_samples  # Start of P-wave window
        p_window_end = r_idx - p_end_samples      # End of P-wave window
        
        # QRS/T window: 50ms pre-R to 400ms post-R
        qrst_start_ms = self.QRST_PRE_MS
        qrst_end_ms = self.QRST_POST_MS
        qrst_start_samples = int(qrst_start_ms * sampling_rate / 1000.0)
        qrst_end_samples = int(qrst_end_ms * sampling_rate / 1000.0)
        
        qrst_window_start = r_idx - qrst_start_samples  # Start of QRS/T window
        qrst_window_end = r_idx + qrst_end_samples      # End of QRS/T window
        
        # Extract P-wave window with zero padding if needed
        p_window_length_orig = p_start_samples - p_end_samples
        p_window = np.zeros((n_leads, p_window_length_orig), dtype=beat_raw.dtype)
        
        src_start = max(0, p_window_start)
        src_end = min(n_samples, p_window_end)
        dst_start = max(0, -p_window_start)
        dst_end = dst_start + (src_end - src_start)
        
        if src_start < src_end and dst_start < dst_end:
            p_window[:, dst_start:dst_end] = beat_raw[:, src_start:src_end]
        
        # Extract QRS/T window with zero padding if needed
        qrst_window_length_orig = qrst_start_samples + qrst_end_samples
        qrst_window = np.zeros((n_leads, qrst_window_length_orig), dtype=beat_raw.dtype)
        
        src_start = max(0, qrst_window_start)
        src_end = min(n_samples, qrst_window_end)
        dst_start = max(0, -qrst_window_start)
        dst_end = dst_start + (src_end - src_start)
        
        if src_start < src_end and dst_start < dst_end:
            qrst_window[:, dst_start:dst_end] = beat_raw[:, src_start:src_end]
        
        # Resample to target sampling rate if needed
        if self.target_sampling_rate and self.target_sampling_rate != sampling_rate:
            from scipy import signal as scipy_signal
            
            # Resample P-wave window
            p_resampled = np.zeros((n_leads, self.p_window_length), dtype=np.float32)
            for lead_idx in range(n_leads):
                try:
                    p_resampled[lead_idx, :] = scipy_signal.resample_poly(
                        p_window[lead_idx, :],
                        self.p_window_length,
                        p_window_length_orig
                    )
                except:
                    # Linear interpolation fallback
                    orig_idx = np.linspace(0, p_window_length_orig - 1, p_window_length_orig)
                    target_idx = np.linspace(0, p_window_length_orig - 1, self.p_window_length)
                    p_resampled[lead_idx, :] = np.interp(target_idx, orig_idx, p_window[lead_idx, :])
            p_window = p_resampled
            
            # Resample QRS/T window
            qrst_resampled = np.zeros((n_leads, self.qrst_window_length), dtype=np.float32)
            for lead_idx in range(n_leads):
                try:
                    qrst_resampled[lead_idx, :] = scipy_signal.resample_poly(
                        qrst_window[lead_idx, :],
                        self.qrst_window_length,
                        qrst_window_length_orig
                    )
                except:
                    # Linear interpolation fallback
                    orig_idx = np.linspace(0, qrst_window_length_orig - 1, qrst_window_length_orig)
                    target_idx = np.linspace(0, qrst_window_length_orig - 1, self.qrst_window_length)
                    qrst_resampled[lead_idx, :] = np.interp(target_idx, orig_idx, qrst_window[lead_idx, :])
            qrst_window = qrst_resampled
        
        return p_window.astype(np.float32), qrst_window.astype(np.float32)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Get a dual-window sample.
        
        Returns:
            Tuple of (ecg_p, ecg_qrst, age, sex, label)
            - ecg_p: P-wave window tensor (12, 275)
            - ecg_qrst: QRS/T window tensor (12, 225)
            - age: Age tensor (1,) - z-scored
            - sex: Sex tensor (1,) - encoded as -0.5/+0.5
            - label: Label tensor (1,)
        """
        xml_path = self.xml_paths[idx]
        label = self.labels[idx]
        
        # Get clinical features
        age_tensor = torch.tensor([0.0], dtype=torch.float32)
        sex_tensor = torch.tensor([0.0], dtype=torch.float32)
        
        if self.clinical_features is not None and idx < len(self.clinical_features):
            clin = self.clinical_features[idx]
            if clin is not None:
                if isinstance(clin, dict):
                    gender = clin.get('gender', None)
                    age = clin.get('age_at_surgery', None)
                else:
                    gender = getattr(clin, 'gender', None) if hasattr(clin, 'gender') else None
                    age = getattr(clin, 'age_at_surgery', None) if hasattr(clin, 'age_at_surgery') else None
                
                # Sex: encode as -0.5/+0.5
                if pd.notna(gender) and gender is not None:
                    sex_val = float(gender) - 0.5
                else:
                    sex_val = 0.0
                sex_tensor = torch.tensor([sex_val], dtype=torch.float32)
                
                # Age: z-score
                if pd.notna(age) and age is not None and age > 0:
                    age_val = float(age)
                    if self.age_std > 0:
                        age_val = (age_val - self.age_mean) / self.age_std
                    else:
                        age_val = 0.0
                else:
                    age_val = 0.0
                age_tensor = torch.tensor([age_val], dtype=torch.float32)
        
        # Load median beat from XML
        try:
            beat_raw, metadata = load_median_beat_from_xml(xml_path)
            sampling_rate = metadata.get('sampling_rate', 500.0)
        except Exception as e:
            logger.warning(f"Error loading {xml_path}: {e}. Using zero arrays.")
            p_window = np.zeros((12, self.p_window_length), dtype=np.float32)
            qrst_window = np.zeros((12, self.qrst_window_length), dtype=np.float32)
            label_tensor = torch.tensor(label, dtype=torch.float32)
            return (
                torch.from_numpy(p_window).float(),
                torch.from_numpy(qrst_window).float(),
                age_tensor,
                sex_tensor,
                label_tensor
            )
        
        # Extract dual windows
        try:
            p_window, qrst_window = self._extract_dual_windows(beat_raw, sampling_rate)
        except Exception as e:
            logger.warning(f"Error extracting dual windows for {xml_path}: {e}. Using zero arrays.")
            p_window = np.zeros((12, self.p_window_length), dtype=np.float32)
            qrst_window = np.zeros((12, self.qrst_window_length), dtype=np.float32)
        
        # Normalize (per-lead z-score)
        if self.normalize:
            p_window = z_score_normalize(p_window, axis=1)
            qrst_window = z_score_normalize(qrst_window, axis=1)
        
        # Emphasize atrial leads (II, aVF, V1)
        if self.emphasize_atrial_leads:
            p_window = apply_atrial_lead_emphasis(p_window, emphasis_factor=1.2)
            qrst_window = apply_atrial_lead_emphasis(qrst_window, emphasis_factor=1.2)
        
        # Data augmentation (mild)
        if self.augment:
            # Gaussian noise
            if np.random.rand() < 0.5:
                p_window = add_gaussian_noise(p_window, std=0.02)
                qrst_window = add_gaussian_noise(qrst_window, std=0.02)
            
            # Amplitude scaling
            if np.random.rand() < 0.5:
                scale = np.random.uniform(0.9, 1.1)
                p_window = p_window * scale
                qrst_window = qrst_window * scale
        
        # Convert to tensors
        ecg_p_tensor = torch.from_numpy(p_window).float()
        ecg_qrst_tensor = torch.from_numpy(qrst_window).float()
        label_tensor = torch.tensor(label, dtype=torch.float32)
        
        return ecg_p_tensor, ecg_qrst_tensor, age_tensor, sex_tensor, label_tensor

