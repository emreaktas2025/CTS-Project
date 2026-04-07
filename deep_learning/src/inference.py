"""
Inference script for POAF prediction on new ECG data.
"""

import torch
import numpy as np
import pandas as pd
from typing import List, Optional, Dict
import os
import logging
from pathlib import Path

from .model.cnn_transformer import CNNTransformer
from .xml_parser import parse_philips_xml
from .preprocessing import preprocess_ecg

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class POAFPredictor:
    """Predictor class for POAF prediction."""
    
    def __init__(
        self,
        model_path: str,
        device: Optional[torch.device] = None,
        target_length: int = 5000,
        normalize: bool = True,
        apply_filter: bool = True,
        sampling_rate: float = 500.0
    ):
        """
        Initialize predictor.
        
        Args:
            model_path: Path to trained model checkpoint
            device: Device to run inference on
            target_length: Target length for each lead
            normalize: Whether to normalize signals
            apply_filter: Whether to apply bandpass filter
            sampling_rate: Sampling rate in Hz
        """
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.device = device
        self.target_length = target_length
        self.normalize = normalize
        self.apply_filter = apply_filter
        self.sampling_rate = sampling_rate
        
        # Load model
        logger.info(f"Loading model from {model_path}")
        checkpoint = torch.load(model_path, map_location=device)
        
        # Initialize model (you may need to adjust model parameters)
        self.model = CNNTransformer()
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(device)
        self.model.eval()
        
        logger.info(f"Model loaded successfully. Using device: {device}")
    
    def predict_single(self, xml_path: str) -> Dict:
        """
        Predict POAF for a single XML file.
        
        Args:
            xml_path: Path to XML file
            
        Returns:
            Dictionary with prediction results
        """
        # Parse XML
        try:
            ecg, metadata = parse_philips_xml(xml_path, self.target_length)
        except Exception as e:
            logger.error(f"Error parsing {xml_path}: {e}")
            return {
                'xml_path': xml_path,
                'error': str(e),
                'probability': None,
                'prediction': None
            }
        
        # Preprocess
        ecg = preprocess_ecg(
            ecg,
            normalize=self.normalize,
            apply_filter=self.apply_filter,
            remove_baseline=False,
            sampling_rate=self.sampling_rate
        )
        
        # Convert to tensor
        ecg_tensor = torch.from_numpy(ecg).float().unsqueeze(0).to(self.device)  # (1, 12, 5000)
        
        # Predict
        with torch.no_grad():
            logits = self.model(ecg_tensor)
            probability = torch.sigmoid(logits).cpu().item()
            prediction = 1 if probability >= 0.5 else 0
        
        return {
            'xml_path': xml_path,
            'probability': probability,
            'prediction': prediction,
            'metadata': metadata
        }
    
    def predict_batch(self, xml_paths: List[str], batch_size: int = 32) -> pd.DataFrame:
        """
        Predict POAF for multiple XML files.
        
        Args:
            xml_paths: List of XML file paths
            batch_size: Batch size for processing
            
        Returns:
            DataFrame with predictions
        """
        results = []
        
        for i in range(0, len(xml_paths), batch_size):
            batch_paths = xml_paths[i:i + batch_size]
            logger.info(f"Processing batch {i // batch_size + 1}/{(len(xml_paths) + batch_size - 1) // batch_size}")
            
            # Parse and preprocess batch
            ecgs = []
            valid_paths = []
            
            for xml_path in batch_paths:
                try:
                    ecg, metadata = parse_philips_xml(xml_path, self.target_length)
                    ecg = preprocess_ecg(
                        ecg,
                        normalize=self.normalize,
                        apply_filter=self.apply_filter,
                        remove_baseline=False,
                        sampling_rate=self.sampling_rate
                    )
                    ecgs.append(ecg)
                    valid_paths.append(xml_path)
                except Exception as e:
                    logger.warning(f"Error processing {xml_path}: {e}")
                    results.append({
                        'xml_path': xml_path,
                        'probability': None,
                        'prediction': None,
                        'error': str(e)
                    })
            
            if len(ecgs) > 0:
                # Convert to tensor
                ecg_tensor = torch.from_numpy(np.array(ecgs)).float().to(self.device)
                
                # Predict
                with torch.no_grad():
                    logits = self.model(ecg_tensor)
                    probabilities = torch.sigmoid(logits).cpu().numpy().flatten()
                    predictions = (probabilities >= 0.5).astype(int)
                
                # Store results
                for xml_path, prob, pred in zip(valid_paths, probabilities, predictions):
                    results.append({
                        'xml_path': xml_path,
                        'probability': float(prob),
                        'prediction': int(pred)
                    })
        
        return pd.DataFrame(results)
    
    def extract_features(self, xml_path: str) -> np.ndarray:
        """
        Extract features from ECG before classifier head.
        
        Args:
            xml_path: Path to XML file
            
        Returns:
            Feature vector
        """
        # Parse and preprocess
        ecg, _ = parse_philips_xml(xml_path, self.target_length)
        ecg = preprocess_ecg(
            ecg,
            normalize=self.normalize,
            apply_filter=self.apply_filter,
            remove_baseline=False,
            sampling_rate=self.sampling_rate
        )
        
        # Convert to tensor
        ecg_tensor = torch.from_numpy(ecg).float().unsqueeze(0).to(self.device)
        
        # Extract features
        with torch.no_grad():
            features = self.model.get_features(ecg_tensor)
        
        return features.cpu().numpy().flatten()


def predict_from_directory(
    model_path: str,
    xml_dir: str,
    output_path: Optional[str] = None,
    batch_size: int = 32,
    device: Optional[torch.device] = None
) -> pd.DataFrame:
    """
    Predict POAF for all XML files in a directory.
    
    Args:
        model_path: Path to trained model
        xml_dir: Directory containing XML files
        output_path: Path to save predictions CSV
        batch_size: Batch size
        device: Device to run on
        
    Returns:
        DataFrame with predictions
    """
    # Find all XML files
    xml_files = list(Path(xml_dir).glob("*.xml"))
    xml_paths = [str(f) for f in xml_files]
    
    logger.info(f"Found {len(xml_paths)} XML files in {xml_dir}")
    
    # Initialize predictor
    predictor = POAFPredictor(model_path, device=device)
    
    # Predict
    results_df = predictor.predict_batch(xml_paths, batch_size=batch_size)
    
    # Save if output path provided
    if output_path:
        results_df.to_csv(output_path, index=False)
        logger.info(f"Predictions saved to {output_path}")
    
    return results_df


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="POAF Prediction Inference")
    parser.add_argument("--model_path", type=str, required=True, help="Path to trained model")
    parser.add_argument("--xml_path", type=str, help="Path to single XML file")
    parser.add_argument("--xml_dir", type=str, help="Directory containing XML files")
    parser.add_argument("--output", type=str, help="Output CSV path")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    
    args = parser.parse_args()
    
    if args.xml_path:
        # Single file prediction
        predictor = POAFPredictor(args.model_path)
        result = predictor.predict_single(args.xml_path)
        print(f"Prediction: {result['prediction']}, Probability: {result['probability']:.4f}")
    elif args.xml_dir:
        # Directory prediction
        results_df = predict_from_directory(
            args.model_path,
            args.xml_dir,
            output_path=args.output,
            batch_size=args.batch_size
        )
        print(f"\nPredictions summary:")
        print(results_df['prediction'].value_counts())
    else:
        parser.print_help()

