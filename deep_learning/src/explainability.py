"""
Explainability utilities for ECG CNN models.

Includes saliency maps, lead importance, and temporal importance analysis.
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict, Optional
import os
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

STANDARD_LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def compute_saliency_maps(
    model: nn.Module,
    ecg_window: torch.Tensor,
    device: torch.device,
    method: str = 'integrated_gradients'
) -> np.ndarray:
    """
    Compute saliency maps for an ECG window.
    
    Args:
        model: Trained model
        ecg_window: ECG window tensor of shape (12, 600) or (1, 12, 600)
        device: Device to run on
        method: Method to use ('integrated_gradients' or 'gradient')
        
    Returns:
        Saliency map of shape (12, 600)
    """
    model.eval()
    
    # Ensure batch dimension
    if len(ecg_window.shape) == 2:
        ecg_window = ecg_window.unsqueeze(0)
    
    ecg_window = ecg_window.to(device)
    ecg_window.requires_grad_(True)
    
    if method == 'integrated_gradients':
        # Integrated Gradients: average gradients along path from baseline to input
        baseline = torch.zeros_like(ecg_window)
        n_steps = 50
        alphas = torch.linspace(0, 1, n_steps).to(device)
        
        integrated_grads = torch.zeros_like(ecg_window)
        
        for alpha in alphas:
            interpolated = baseline + alpha * (ecg_window - baseline)
            interpolated.requires_grad_(True)
            
            output = model(interpolated)
            output.backward(torch.ones_like(output))
            
            if interpolated.grad is not None:
                integrated_grads += interpolated.grad
            
            model.zero_grad()
        
        integrated_grads /= n_steps
        saliency = (ecg_window - baseline) * integrated_grads
        saliency = saliency.abs()
        
    else:  # method == 'gradient'
        # Simple gradient-based saliency
        output = model(ecg_window)
        output.backward(torch.ones_like(output))
        
        if ecg_window.grad is not None:
            saliency = ecg_window.grad.abs()
        else:
            saliency = torch.zeros_like(ecg_window)
        
        model.zero_grad()
    
    # Remove batch dimension and convert to numpy
    saliency = saliency.squeeze(0).cpu().detach().numpy()
    
    return saliency


def compute_lead_importance(
    saliency_maps: List[np.ndarray],
    lead_names: Optional[List[str]] = None
) -> Dict[str, float]:
    """
    Compute lead importance from saliency maps.
    
    Args:
        saliency_maps: List of saliency maps, each of shape (12, 600)
        lead_names: List of lead names (default: STANDARD_LEADS)
        
    Returns:
        Dictionary mapping lead names to importance scores
    """
    if lead_names is None:
        lead_names = STANDARD_LEADS
    
    # Aggregate saliency across all maps
    aggregated = np.zeros((12, 600))
    for saliency in saliency_maps:
        aggregated += saliency
    
    # Average across time dimension to get per-lead importance
    lead_importance = np.mean(aggregated, axis=1)
    
    # Normalize
    total_importance = lead_importance.sum()
    if total_importance > 0:
        lead_importance = lead_importance / total_importance
    
    # Create dictionary
    importance_dict = {lead: float(score) for lead, score in zip(lead_names, lead_importance)}
    
    # Sort by importance
    sorted_importance = dict(sorted(importance_dict.items(), key=lambda x: x[1], reverse=True))
    
    return sorted_importance


def compute_temporal_importance(
    saliency_maps: List[np.ndarray],
    sampling_rate: float = 500.0
) -> Dict[str, float]:
    """
    Compute temporal importance (P-wave, PR segment, QRS+ST).
    
    Args:
        saliency_maps: List of saliency maps, each of shape (12, 600)
        sampling_rate: Sampling rate in Hz
        
    Returns:
        Dictionary with importance scores for each temporal region
    """
    # Define time zones (in samples)
    # P-wave: samples 0-150 (first 100-150)
    # PR segment: samples 150-250 (next 50-100)
    # QRS+ST: samples 250-600 (rest)
    p_wave_start = 0
    p_wave_end = 150
    pr_start = 150
    pr_end = 250
    qrs_st_start = 250
    qrs_st_end = 600
    
    # Aggregate saliency across all maps
    aggregated = np.zeros((12, 600))
    for saliency in saliency_maps:
        aggregated += saliency
    
    # Average across leads
    temporal_saliency = np.mean(aggregated, axis=0)
    
    # Compute mean saliency in each region
    p_wave_importance = np.mean(temporal_saliency[p_wave_start:p_wave_end])
    pr_importance = np.mean(temporal_saliency[pr_start:pr_end])
    qrs_st_importance = np.mean(temporal_saliency[qrs_st_start:qrs_st_end])
    
    # Normalize
    total = p_wave_importance + pr_importance + qrs_st_importance
    if total > 0:
        p_wave_importance /= total
        pr_importance /= total
        qrs_st_importance /= total
    
    return {
        'p_wave': float(p_wave_importance),
        'pr_segment': float(pr_importance),
        'qrs_st': float(qrs_st_importance)
    }


def plot_saliency_overlay(
    ecg_window: np.ndarray,
    saliency_map: np.ndarray,
    lead_names: Optional[List[str]] = None,
    save_path: Optional[str] = None,
    leads_to_plot: Optional[List[str]] = None
):
    """
    Plot ECG window with saliency overlay.
    
    Args:
        ecg_window: ECG window of shape (12, 600)
        saliency_map: Saliency map of shape (12, 600)
        lead_names: List of lead names
        save_path: Path to save figure
        leads_to_plot: Which leads to plot (default: ['II', 'V1'])
    """
    if lead_names is None:
        lead_names = STANDARD_LEADS
    
    if leads_to_plot is None:
        leads_to_plot = ['II', 'V1']
    
    # Find indices of leads to plot
    lead_indices = [lead_names.index(lead) for lead in leads_to_plot if lead in lead_names]
    
    if len(lead_indices) == 0:
        logger.warning("No valid leads to plot, using first two leads")
        lead_indices = [0, 1]
        leads_to_plot = [lead_names[0], lead_names[1]]
    
    n_leads = len(lead_indices)
    fig, axes = plt.subplots(n_leads, 1, figsize=(12, 4 * n_leads))
    
    if n_leads == 1:
        axes = [axes]
    
    time_axis = np.arange(ecg_window.shape[1]) / 500.0  # Convert to seconds
    
    for idx, (ax, lead_idx) in enumerate(zip(axes, lead_indices)):
        lead_name = leads_to_plot[idx]
        ecg_signal = ecg_window[lead_idx, :]
        saliency = saliency_map[lead_idx, :]
        
        # Normalize saliency for visualization
        saliency_norm = (saliency - saliency.min()) / (saliency.max() - saliency.min() + 1e-8)
        
        # Plot saliency as background
        ax.fill_between(time_axis, -1, 1, where=saliency_norm > 0.1, 
                       alpha=0.3, color='red', label='High Saliency')
        
        # Plot ECG signal
        ax.plot(time_axis, ecg_signal, 'b-', linewidth=1.5, label='ECG Signal')
        ax.set_ylabel(f'{lead_name} (µV)', fontsize=10)
        ax.set_title(f'Lead {lead_name} with Saliency Overlay', fontsize=12)
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper right')
        
        if idx == len(axes) - 1:
            ax.set_xlabel('Time (seconds)', fontsize=10)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved saliency plot to {save_path}")
    else:
        plt.show()
    
    plt.close()


def analyze_patient_explainability(
    model: nn.Module,
    ecg_windows: List[torch.Tensor],
    device: torch.device,
    patient_id: str,
    output_dir: str = "output/explainability",
    lead_names: Optional[List[str]] = None
) -> Dict:
    """
    Analyze explainability for a single patient across all windows.
    
    Args:
        model: Trained model
        ecg_windows: List of ECG windows for this patient
        device: Device to run on
        patient_id: Patient identifier
        output_dir: Directory to save outputs
        lead_names: List of lead names
        
    Returns:
        Dictionary with explainability analysis
    """
    if lead_names is None:
        lead_names = STANDARD_LEADS
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Compute saliency for each window
    saliency_maps = []
    for window in ecg_windows:
        saliency = compute_saliency_maps(model, window, device, method='integrated_gradients')
        saliency_maps.append(saliency)
    
    # Lead importance
    lead_importance = compute_lead_importance(saliency_maps, lead_names)
    
    # Temporal importance
    temporal_importance = compute_temporal_importance(saliency_maps)
    
    # Plot saliency overlay for first window
    if len(ecg_windows) > 0:
        first_window_np = ecg_windows[0].squeeze(0).cpu().numpy() if len(ecg_windows[0].shape) == 3 else ecg_windows[0].cpu().numpy()
        first_saliency = saliency_maps[0]
        plot_path = os.path.join(output_dir, f"saliency_{patient_id}.png")
        plot_saliency_overlay(first_window_np, first_saliency, lead_names, save_path=plot_path)
    
    results = {
        'patient_id': patient_id,
        'lead_importance': lead_importance,
        'temporal_importance': temporal_importance,
        'n_windows': len(ecg_windows)
    }
    
    return results

