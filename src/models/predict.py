"""
Prediction utilities for transportation models.

This module provides functions for making predictions with trained models.
"""
from typing import Dict, List, Union, Optional, Tuple
import torch
import numpy as np
import pandas as pd
from pathlib import Path
import json

# Import model architectures
from .architectures.lstm import LSTMTransportModel, MultiOutputLSTM


def predict(
    model: torch.nn.Module,
    data: Union[np.ndarray, torch.Tensor],
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    batch_size: int = 32,
    return_numpy: bool = True
) -> Union[np.ndarray, torch.Tensor]:
    """Make predictions with a trained model.
    
    Args:
        model: Trained model
        data: Input data (numpy array or torch.Tensor)
        device: Device to run inference on
        batch_size: Batch size for prediction
        return_numpy: Whether to return numpy array or torch.Tensor
        
    Returns:
        Model predictions
    """
    model.eval()
    
    # Convert to tensor if needed
    if isinstance(data, np.ndarray):
        data = torch.from_numpy(data).float()
    
    # Create DataLoader for batching
    dataset = torch.utils.data.TensorDataset(data)
    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=False
    )
    
    all_preds = []
    
    with torch.no_grad():
        for batch in dataloader:
            # Move batch to device
            inputs = batch[0].to(device)
            
            # Forward pass
            outputs = model(inputs)
            
            # Store predictions
            if return_numpy:
                all_preds.append(outputs.cpu().numpy())
            else:
                all_preds.append(outputs)
    
    # Concatenate all predictions
    if return_numpy:
        return np.concatenate(all_preds, axis=0)
    return torch.cat(all_preds, dim=0)


def load_model_for_prediction(
    model_class: torch.nn.Module,
    model_path: str,
    config_path: Optional[str] = None,
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
) -> Tuple[torch.nn.Module, dict]:
    """Load a trained model for prediction.
    
    Args:
        model_class: The model class to instantiate
        model_path: Path to the saved model weights
        config_path: Optional path to model configuration
        device: Device to load the model on
        
    Returns:
        Tuple of (loaded model, model configuration)
    """
    # Load model configuration if provided
    config = {}
    if config_path and Path(config_path).exists():
        with open(config_path, 'r') as f:
            config = json.load(f)
    
    # Initialize model
    model = model_class(**config.get('model_kwargs', {})).to(device)
    
    # Load model weights
    checkpoint = torch.load(model_path, map_location=device)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        # Handle case where the file is just the state dict
        model.load_state_dict(checkpoint)
    
    model.eval()
    
    return model, config


class TransportPredictor:
    """Wrapper class for making predictions with transportation models."""
    
    def __init__(
        self,
        model: torch.nn.Module,
        preprocessor = None,
        postprocessor = None,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        """Initialize the predictor.
        
        Args:
            model: Trained model
            preprocessor: Function to preprocess input data
            postprocessor: Function to postprocess model outputs
            device: Device to run inference on
        """
        self.model = model.to(device)
        self.device = device
        self.preprocessor = preprocessor or (lambda x: x)
        self.postprocessor = postprocessor or (lambda x: x)
        
        # Set model to evaluation mode
        self.model.eval()
    
    @classmethod
    def from_checkpoint(
        cls,
        model_class: torch.nn.Module,
        checkpoint_path: str,
        config: Optional[dict] = None,
        preprocessor = None,
        postprocessor = None,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ) -> 'TransportPredictor':
        """Create a predictor from a saved checkpoint.
        
        Args:
            model_class: The model class to instantiate
            checkpoint_path: Path to the saved model checkpoint
            config: Model configuration (if not included in checkpoint)
            preprocessor: Function to preprocess input data
            postprocessor: Function to postprocess model outputs
            device: Device to load the model on
            
        Returns:
            Initialized TransportPredictor instance
        """
        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=device)
        
        # Get model configuration
        if config is None and 'config' in checkpoint:
            config = checkpoint['config']
        elif config is None:
            config = {}
        
        # Initialize model
        model = model_class(**config.get('model_kwargs', {})).to(device)
        
        # Load model weights
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            # Handle case where the file is just the state dict
            model.load_state_dict(checkpoint)
        
        return cls(model, preprocessor, postprocessor, device)
    
    def predict(
        self,
        X: Union[np.ndarray, pd.DataFrame, torch.Tensor],
        batch_size: int = 32,
        return_numpy: bool = True
    ) -> Union[np.ndarray, torch.Tensor]:
        """Make predictions.
        
        Args:
            X: Input data
            batch_size: Batch size for prediction
            return_numpy: Whether to return numpy array or torch.Tensor
            
        Returns:
            Model predictions
        """
        # Preprocess input
        X_processed = self.preprocessor(X)
        
        # Convert to tensor if needed
        if isinstance(X_processed, np.ndarray):
            X_processed = torch.from_numpy(X_processed).float()
        
        # Create DataLoader for batching
        dataset = torch.utils.data.TensorDataset(X_processed)
        dataloader = torch.utils.data.DataLoader(
            dataset, batch_size=batch_size, shuffle=False
        )
        
        all_preds = []
        
        with torch.no_grad():
            for batch in dataloader:
                # Move batch to device
                inputs = batch[0].to(self.device)
                
                # Forward pass
                outputs = self.model(inputs)
                
                # Store predictions
                if return_numpy:
                    outputs = outputs.cpu().numpy()
                    
                    # Postprocess if needed
                    if self.postprocessor is not None:
                        outputs = self.postprocessor(outputs)
                    
                    all_preds.append(outputs)
                else:
                    all_preds.append(outputs)
        
        # Concatenate all predictions
        if return_numpy:
            return np.concatenate(all_preds, axis=0)
        return torch.cat(all_preds, dim=0)
    
    def __call__(self, *args, **kwargs):
        """Make predictions using the call syntax."""
        return self.predict(*args, **kwargs)
