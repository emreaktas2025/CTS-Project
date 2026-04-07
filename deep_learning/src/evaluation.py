"""
Patient-level evaluation utilities.

Aggregates window-level predictions to patient-level predictions.
"""

import torch
import numpy as np
import pandas as pd
from typing import List, Tuple, Dict, Optional
import logging
from torch.utils.data import DataLoader

try:
    from .dataset import ECGDataset
    from .training.metrics import calculate_metrics
except ImportError:
    from dataset import ECGDataset
    from training.metrics import calculate_metrics

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def aggregate_window_predictions(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    method: str = 'mean',
    patient_ids: Optional[List[str]] = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Aggregate window-level predictions to patient-level predictions.
    
    Args:
        model: Trained model
        dataloader: DataLoader with windows (must have use_windows=True)
        device: Device to run inference on
        method: Aggregation method ('mean' or 'max')
        patient_ids: Optional list of patient IDs (if None, will use indices)
        
    Returns:
        Tuple of (patient_ids, patient_probs, patient_labels)
        - patient_ids: Array of patient identifiers
        - patient_probs: Array of aggregated probabilities per patient
        - patient_labels: Array of true labels per patient
    """
    model.eval()
    
    # Collect all window predictions
    window_probs = []
    window_labels = []
    window_patient_indices = []
    
    with torch.no_grad():
        for batch_idx, (ecg, labels) in enumerate(dataloader):
            ecg = ecg.to(device)
            labels = labels.cpu().numpy()
            
            # Get predictions
            logits = model(ecg)
            probs = torch.sigmoid(logits).cpu().numpy().flatten()
            
            window_probs.extend(probs)
            window_labels.extend(labels)
            
            # Get patient indices from dataset
            dataset = dataloader.dataset
            if hasattr(dataset, 'window_indices') and dataset.window_indices is not None:
                batch_start = batch_idx * dataloader.batch_size
                batch_end = min(batch_start + len(probs), len(dataset.window_indices))
                for i in range(batch_start, batch_end):
                    if i < len(dataset.window_indices):
                        file_idx, _ = dataset.window_indices[i]
                        window_patient_indices.append(file_idx)
            else:
                # Fallback: use batch index
                window_patient_indices.extend([batch_idx] * len(probs))
    
    window_probs = np.array(window_probs)
    window_labels = np.array(window_labels)
    window_patient_indices = np.array(window_patient_indices)
    
    # Get patient-level labels (from original dataset)
    dataset = dataloader.dataset
    if hasattr(dataset, 'labels'):
        patient_labels_dict = {}
        for idx in np.unique(window_patient_indices):
            # Find first window for this patient to get label
            first_window_idx = np.where(window_patient_indices == idx)[0][0]
            patient_labels_dict[idx] = dataset.labels[idx]
    else:
        # Fallback: use window labels (should be same for all windows of a patient)
        patient_labels_dict = {}
        for idx in np.unique(window_patient_indices):
            first_window_idx = np.where(window_patient_indices == idx)[0][0]
            patient_labels_dict[idx] = window_labels[first_window_idx]
    
    # Aggregate by patient
    unique_patient_indices = np.unique(window_patient_indices)
    patient_probs = []
    patient_labels_list = []
    patient_ids_list = []
    
    for patient_idx in unique_patient_indices:
        mask = window_patient_indices == patient_idx
        patient_window_probs = window_probs[mask]
        
        if method == 'mean':
            patient_prob = np.mean(patient_window_probs)
        elif method == 'max':
            patient_prob = np.max(patient_window_probs)
        else:
            raise ValueError(f"Unknown aggregation method: {method}")
        
        patient_probs.append(patient_prob)
        patient_labels_list.append(patient_labels_dict[patient_idx])
        
        # Use provided patient_ids or create from indices
        if patient_ids is not None and patient_idx < len(patient_ids):
            patient_ids_list.append(patient_ids[patient_idx])
        else:
            patient_ids_list.append(f"patient_{patient_idx}")
    
    patient_probs = np.array(patient_probs)
    patient_labels = np.array(patient_labels_list)
    patient_ids_array = np.array(patient_ids_list)
    
    logger.info(f"Aggregated {len(window_probs)} window predictions to {len(patient_probs)} patient predictions")
    logger.info(f"  Method: {method}")
    logger.info(f"  Patient label distribution: {np.bincount(patient_labels.astype(int))}")
    
    return patient_ids_array, patient_probs, patient_labels


def evaluate_patient_level(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    aggregation_method: str = 'mean',
    patient_ids: Optional[List[str]] = None,
    threshold: float = 0.5
) -> Dict:
    """
    Evaluate model at patient level by aggregating window predictions.
    
    Args:
        model: Trained model
        dataloader: DataLoader with windows
        device: Device to run inference on
        aggregation_method: 'mean' or 'max'
        patient_ids: Optional list of patient IDs
        threshold: Classification threshold
        
    Returns:
        Dictionary of patient-level metrics
    """
    # Aggregate predictions
    patient_ids_array, patient_probs, patient_labels = aggregate_window_predictions(
        model, dataloader, device, method=aggregation_method, patient_ids=patient_ids
    )
    
    # Convert to binary predictions
    patient_preds = (patient_probs >= threshold).astype(int)
    
    # Calculate metrics
    metrics = calculate_metrics(patient_labels, patient_preds, patient_probs)
    
    # Add aggregation method to metrics
    metrics['aggregation_method'] = aggregation_method
    metrics['n_patients'] = len(patient_probs)
    
    return metrics, patient_ids_array, patient_probs, patient_labels


def evaluate_both_aggregations(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    patient_ids: Optional[List[str]] = None,
    threshold: float = 0.5
) -> Dict:
    """
    Evaluate using both mean and max aggregation methods.
    
    Args:
        model: Trained model
        dataloader: DataLoader with windows
        device: Device to run inference on
        patient_ids: Optional list of patient IDs
        threshold: Classification threshold
        
    Returns:
        Dictionary with metrics for both methods
    """
    results = {}
    
    # Mean aggregation
    metrics_mean, ids_mean, probs_mean, labels_mean = evaluate_patient_level(
        model, dataloader, device, aggregation_method='mean', 
        patient_ids=patient_ids, threshold=threshold
    )
    results['mean'] = {
        'metrics': metrics_mean,
        'patient_ids': ids_mean,
        'patient_probs': probs_mean,
        'patient_labels': labels_mean
    }
    
    # Max aggregation
    metrics_max, ids_max, probs_max, labels_max = evaluate_patient_level(
        model, dataloader, device, aggregation_method='max',
        patient_ids=patient_ids, threshold=threshold
    )
    results['max'] = {
        'metrics': metrics_max,
        'patient_ids': ids_max,
        'patient_probs': probs_max,
        'patient_labels': labels_max
    }
    
    return results

