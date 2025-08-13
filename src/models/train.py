"""
Training utilities for transportation prediction models.

This module provides functions for training, validating, and evaluating models.
"""
from typing import Dict, List, Tuple, Optional, Union
import os
import time
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

# Import model architectures
from .architectures.lstm import LSTMTransportModel, MultiOutputLSTM


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    clip_grad: Optional[float] = None
) -> float:
    """Train the model for one epoch.
    
    Args:
        model: The model to train
        dataloader: DataLoader for training data
        criterion: Loss function
        optimizer: Optimizer
        device: Device to run training on
        clip_grad: If not None, clip gradients to this value
        
    Returns:
        Average training loss for the epoch
    """
    model.train()
    total_loss = 0.0
    
    for batch_idx, (inputs, targets) in enumerate(dataloader):
        # Move data to device
        inputs = inputs.to(device)
        targets = targets.to(device)
        
        # Zero gradients
        optimizer.zero_grad()
        
        # Forward pass
        outputs = model(inputs)
        
        # Calculate loss
        loss = criterion(outputs, targets)
        
        # Backward pass and optimize
        loss.backward()
        
        # Clip gradients if specified
        if clip_grad is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
        
        optimizer.step()
        
        # Update running loss
        total_loss += loss.item()
        
        # Reset hidden state for models that maintain state
        if hasattr(model, 'reset_hidden'):
            model.reset_hidden()
    
    return total_loss / len(dataloader)


def validate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Validate the model.
    
    Args:
        model: The model to validate
        dataloader: DataLoader for validation data
        criterion: Loss function
        device: Device to run validation on
        
    Returns:
        Tuple of (average loss, all predictions, all targets)
    """
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for inputs, targets in dataloader:
            # Move data to device
            inputs = inputs.to(device)
            targets = targets.to(device)
            
            # Forward pass
            outputs = model(inputs)
            
            # Calculate loss
            loss = criterion(outputs, targets)
            total_loss += loss.item()
            
            # Store predictions and targets
            all_preds.append(outputs.detach().cpu().numpy())
            all_targets.append(targets.detach().cpu().numpy())
    
    # Concatenate all predictions and targets
    all_preds = np.concatenate(all_preds, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)
    
    return total_loss / len(dataloader), all_preds, all_targets


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
    num_epochs: int = 100,
    early_stopping_patience: int = 10,
    clip_grad: Optional[float] = None,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    model_dir: str = "models",
    model_name: str = "transport_model",
    save_best: bool = True,
    verbose: bool = True
) -> Dict[str, List[float]]:
    """Train the model with early stopping.
    
    Args:
        model: The model to train
        train_loader: DataLoader for training data
        val_loader: DataLoader for validation data
        criterion: Loss function
        optimizer: Optimizer
        scheduler: Learning rate scheduler
        num_epochs: Maximum number of epochs to train for
        early_stopping_patience: Number of epochs to wait before early stopping
        clip_grad: If not None, clip gradients to this value
        device: Device to run training on
        model_dir: Directory to save models
        model_name: Base name for saved models
        save_best: Whether to save the best model
        verbose: Whether to print training progress
        
    Returns:
        Dictionary containing training and validation metrics
    """
    # Create model directory if it doesn't exist
    os.makedirs(model_dir, exist_ok=True)
    
    # Initialize variables for early stopping
    best_val_loss = float('inf')
    epochs_without_improvement = 0
    
    # Store metrics
    metrics = {
        'train_loss': [],
        'val_loss': [],
        'lr': []
    }
    
    # Training loop
    for epoch in range(num_epochs):
        start_time = time.time()
        
        # Train for one epoch
        train_loss = train_epoch(
            model, train_loader, criterion, optimizer, device, clip_grad
        )
        
        # Validate
        val_loss, val_preds, val_targets = validate(
            model, val_loader, criterion, device
        )
        
        # Update learning rate
        current_lr = optimizer.param_groups[0]['lr']
        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_loss)
            else:
                scheduler.step()
        
        # Store metrics
        metrics['train_loss'].append(train_loss)
        metrics['val_loss'].append(val_loss)
        metrics['lr'].append(current_lr)
        
        # Check for improvement
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improvement = 0
            
            # Save the best model
            if save_best:
                model_path = os.path.join(model_dir, f"{model_name}_best.pt")
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_loss': val_loss,
                    'metrics': metrics
                }, model_path)
        else:
            epochs_without_improvement += 1
        
        # Print progress
        if verbose:
            epoch_time = time.time() - start_time
            print(
                f"Epoch {epoch+1}/{num_epochs} | "
                f"Train Loss: {train_loss:.6f} | "
                f"Val Loss: {val_loss:.6f} | "
                f"LR: {current_lr:.6f} | "
                f"Time: {epoch_time:.2f}s"
            )
        
        # Early stopping
        if epochs_without_improvement >= early_stopping_patience:
            if verbose:
                print(f"Early stopping after {epoch+1} epochs")
            break
    
    # Save the final model
    if save_best:
        final_model_path = os.path.join(model_dir, f"{model_name}_final.pt")
        torch.save({
            'epoch': num_epochs,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_loss': val_loss,
            'metrics': metrics
        }, final_model_path)
    
    return metrics


def load_model(
    model_class: nn.Module,
    model_path: str,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    **model_kwargs
) -> Tuple[nn.Module, Dict]:
    """Load a trained model from disk.
    
    Args:
        model_class: The model class to instantiate
        model_path: Path to the saved model
        device: Device to load the model on
        **model_kwargs: Additional keyword arguments for model initialization
        
    Returns:
        Tuple of (loaded model, checkpoint dictionary)
    """
    checkpoint = torch.load(model_path, map_location=device)
    
    # Initialize model
    model = model_class(**model_kwargs).to(device)
    
    # Load model weights
    model.load_state_dict(checkpoint['model_state_dict'])
    
    return model, checkpoint


def save_training_metrics(
    metrics: Dict[str, List[float]],
    output_dir: str,
    model_name: str
) -> None:
    """Save training metrics to a CSV file.
    
    Args:
        metrics: Dictionary of metrics
        output_dir: Directory to save the metrics
        model_name: Base name for the output file
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Create DataFrame from metrics
    metrics_df = pd.DataFrame(metrics)
    
    # Save to CSV
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(output_dir, f"{model_name}_metrics_{timestamp}.csv")
    metrics_df.to_csv(output_path, index=False)
    
    print(f"Metrics saved to {output_path}")
