"""
Training utilities for multimodal property valuation
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from typing import Dict, List, Tuple, Optional, Any
import time
from pathlib import Path
import json
import logging
from collections import defaultdict
import matplotlib.pyplot as plt
import seaborn as sns

logger = logging.getLogger(__name__)

class EarlyStopping:
    """Early stopping utility"""
    
    def __init__(self, patience: int = 10, min_delta: float = 0.0, restore_best: bool = True):
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best = restore_best
        self.best_loss = None
        self.counter = 0
        self.best_weights = None
        
    def __call__(self, val_loss: float, model: nn.Module) -> bool:
        if self.best_loss is None:
            self.best_loss = val_loss
            self.save_checkpoint(model)
        elif val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            self.save_checkpoint(model)
        else:
            self.counter += 1
            
        if self.counter >= self.patience:
            if self.restore_best:
                self.restore_checkpoint(model)
            return True
        return False
    
    def save_checkpoint(self, model: nn.Module):
        self.best_weights = model.state_dict().copy()
    
    def restore_checkpoint(self, model: nn.Module):
        if self.best_weights is not None:
            model.load_state_dict(self.best_weights)

class MetricsTracker:
    """Track training and validation metrics"""
    
    def __init__(self):
        self.metrics = defaultdict(list)
    
    def update(self, **kwargs):
        for key, value in kwargs.items():
            self.metrics[key].append(value)
    
    def get_latest(self, key: str) -> float:
        return self.metrics[key][-1] if self.metrics[key] else 0.0
    
    def get_best(self, key: str, mode: str = 'min') -> float:
        if not self.metrics[key]:
            return 0.0
        return min(self.metrics[key]) if mode == 'min' else max(self.metrics[key])
    
    def to_dict(self) -> Dict:
        return dict(self.metrics)
    
    def plot_metrics(self, save_path: Optional[str] = None):
        """Plot training metrics"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes = axes.flatten()
        
        metric_pairs = [
            ('train_loss', 'val_loss'),
            ('train_rmse', 'val_rmse'),
            ('train_mae', 'val_mae'),
            ('train_r2', 'val_r2')
        ]
        
        for i, (train_metric, val_metric) in enumerate(metric_pairs):
            if train_metric in self.metrics and val_metric in self.metrics:
                epochs = range(1, len(self.metrics[train_metric]) + 1)
                axes[i].plot(epochs, self.metrics[train_metric], label=f'Train {train_metric.split("_")[1].upper()}')
                axes[i].plot(epochs, self.metrics[val_metric], label=f'Val {val_metric.split("_")[1].upper()}')
                axes[i].set_xlabel('Epoch')
                axes[i].set_ylabel(train_metric.split('_')[1].upper())
                axes[i].legend()
                axes[i].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Calculate regression metrics"""
    
    # Handle edge cases
    if len(y_true) == 0 or len(y_pred) == 0:
        return {'rmse': float('inf'), 'mae': float('inf'), 'r2': -float('inf')}
    
    # Ensure arrays are 1D
    y_true = y_true.flatten()
    y_pred = y_pred.flatten()
    
    # Calculate metrics
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    
    # Additional metrics
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-6))) * 100
    
    return {
        'rmse': rmse,
        'mae': mae,
        'r2': r2,
        'mape': mape
    }

class PropertyValuationTrainer:
    """Training pipeline for property valuation models"""
    
    def __init__(self,
                 model: nn.Module,
                 device: torch.device,
                 model_name: str = 'multimodal_model'):
        
        self.model = model.to(device)
        self.device = device
        self.model_name = model_name
        
        # Training components
        self.optimizer = None
        self.scheduler = None
        self.criterion = nn.MSELoss()
        
        # Tracking
        self.metrics_tracker = MetricsTracker()
        self.early_stopping = None
        
    def setup_training(self,
                      optimizer_type: str = 'adamw',
                      learning_rate: float = 1e-3,
                      weight_decay: float = 1e-4,
                      scheduler_type: str = 'reduce_on_plateau',
                      early_stopping_patience: int = 15):
        """Setup optimizer, scheduler, and early stopping"""
        
        # Setup optimizer
        if optimizer_type.lower() == 'adam':
            self.optimizer = optim.Adam(
                self.model.parameters(), 
                lr=learning_rate, 
                weight_decay=weight_decay
            )
        elif optimizer_type.lower() == 'adamw':
            self.optimizer = optim.AdamW(
                self.model.parameters(), 
                lr=learning_rate, 
                weight_decay=weight_decay
            )
        elif optimizer_type.lower() == 'sgd':
            self.optimizer = optim.SGD(
                self.model.parameters(), 
                lr=learning_rate, 
                weight_decay=weight_decay,
                momentum=0.9
            )
        else:
            raise ValueError(f"Unsupported optimizer: {optimizer_type}")
        
        # Setup scheduler
        if scheduler_type == 'reduce_on_plateau':
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode='min', factor=0.5, patience=5
            )
        elif scheduler_type == 'cosine':
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=50
            )
        elif scheduler_type == 'step':
            self.scheduler = optim.lr_scheduler.StepLR(
                self.optimizer, step_size=20, gamma=0.5
            )
        
        # Setup early stopping
        self.early_stopping = EarlyStopping(patience=early_stopping_patience)
        
        logger.info(f"Training setup complete:")
        logger.info(f"  - Optimizer: {optimizer_type}")
        logger.info(f"  - Learning rate: {learning_rate}")
        logger.info(f"  - Scheduler: {scheduler_type}")
        logger.info(f"  - Early stopping patience: {early_stopping_patience}")
    
    def train_epoch(self, train_loader: DataLoader) -> Dict[str, float]:
        """Train for one epoch"""
        
        self.model.train()
        total_loss = 0.0
        predictions = []
        targets = []
        
        for batch_idx, batch in enumerate(train_loader):
            # Move data to device
            if isinstance(batch, dict):
                # Multimodal data
                images = batch['image'].to(self.device)
                tabular = batch['tabular'].to(self.device)
                target = batch['target'].to(self.device).squeeze()
                
                # Forward pass
                self.optimizer.zero_grad()
                
                # Handle different model types
                if hasattr(self.model, 'image_encoder'):  # Multimodal
                    output = self.model(images, tabular).squeeze()
                else:  # Single modality
                    output = self.model(tabular).squeeze()  # Assume tabular for now
                    
            else:
                # Simple batch (tabular only)
                features, target = batch
                features = features.to(self.device)
                target = target.to(self.device)
                
                self.optimizer.zero_grad()
                output = self.model(features).squeeze()
            
            # Calculate loss
            loss = self.criterion(output, target)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Track metrics
            total_loss += loss.item()
            predictions.extend(output.detach().cpu().numpy())
            targets.extend(target.detach().cpu().numpy())
        
        # Calculate epoch metrics
        avg_loss = total_loss / len(train_loader)
        metrics = calculate_metrics(np.array(targets), np.array(predictions))
        metrics['loss'] = avg_loss
        
        return metrics
    
    def validate_epoch(self, val_loader: DataLoader) -> Dict[str, float]:
        """Validate for one epoch"""
        
        self.model.eval()
        total_loss = 0.0
        predictions = []
        targets = []
        
        with torch.no_grad():
            for batch in val_loader:
                # Move data to device
                if isinstance(batch, dict):
                    images = batch['image'].to(self.device)
                    tabular = batch['tabular'].to(self.device)
                    target = batch['target'].to(self.device).squeeze()
                    
                    # Forward pass
                    if hasattr(self.model, 'image_encoder'):
                        output = self.model(images, tabular).squeeze()
                    else:
                        output = self.model(tabular).squeeze()
                        
                else:
                    features, target = batch
                    features = features.to(self.device)
                    target = target.to(self.device)
                    output = self.model(features).squeeze()
                
                # Calculate loss
                loss = self.criterion(output, target)
                
                total_loss += loss.item()
                predictions.extend(output.cpu().numpy())
                targets.extend(target.cpu().numpy())
        
        # Calculate metrics
        avg_loss = total_loss / len(val_loader)
        metrics = calculate_metrics(np.array(targets), np.array(predictions))
        metrics['loss'] = avg_loss
        
        return metrics
    
    def train(self, 
              train_loader: DataLoader,
              val_loader: DataLoader,
              num_epochs: int = 100,
              save_dir: str = 'models',
              verbose: bool = True) -> Dict[str, Any]:
        """Full training loop"""
        
        save_dir = Path(save_dir)
        save_dir.mkdir(exist_ok=True)
        
        best_val_loss = float('inf')
        start_time = time.time()
        
        logger.info(f"Starting training for {num_epochs} epochs...")
        
        for epoch in range(num_epochs):
            epoch_start_time = time.time()
            
            # Train epoch
            train_metrics = self.train_epoch(train_loader)
            
            # Validation epoch
            val_metrics = self.validate_epoch(val_loader)
            
            # Update scheduler
            if self.scheduler:
                if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_metrics['loss'])
                else:
                    self.scheduler.step()
            
            # Track metrics
            self.metrics_tracker.update(
                train_loss=train_metrics['loss'],
                train_rmse=train_metrics['rmse'],
                train_mae=train_metrics['mae'],
                train_r2=train_metrics['r2'],
                val_loss=val_metrics['loss'],
                val_rmse=val_metrics['rmse'],
                val_mae=val_metrics['mae'],
                val_r2=val_metrics['r2']
            )
            
            # Save best model
            if val_metrics['loss'] < best_val_loss:
                best_val_loss = val_metrics['loss']
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_loss': val_metrics['loss'],
                    'metrics': self.metrics_tracker.to_dict()
                }, save_dir / f'{self.model_name}_best.pth')
            
            # Logging
            if verbose and (epoch + 1) % 5 == 0:
                epoch_time = time.time() - epoch_start_time
                logger.info(
                    f"Epoch {epoch+1:3d}/{num_epochs} | "
                    f"Train Loss: {train_metrics['loss']:.4f} | "
                    f"Val Loss: {val_metrics['loss']:.4f} | "
                    f"Val R²: {val_metrics['r2']:.4f} | "
                    f"Time: {epoch_time:.1f}s"
                )
            
            # Early stopping
            if self.early_stopping(val_metrics['loss'], self.model):
                logger.info(f"Early stopping at epoch {epoch+1}")
                break
        
        total_time = time.time() - start_time
        logger.info(f"Training completed in {total_time:.1f}s")
        
        # Save final model and metrics
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'metrics': self.metrics_tracker.to_dict()
        }, save_dir / f'{self.model_name}_final.pth')
        
        # Save metrics
        with open(save_dir / f'{self.model_name}_metrics.json', 'w') as f:
            json.dump(self.metrics_tracker.to_dict(), f, indent=2)
        
        return {
            'best_val_loss': best_val_loss,
            'total_time': total_time,
            'epochs_trained': epoch + 1,
            'final_metrics': self.metrics_tracker.to_dict()
        }
    
    def predict(self, data_loader: DataLoader) -> Tuple[np.ndarray, np.ndarray]:
        """Generate predictions"""
        
        self.model.eval()
        predictions = []
        targets = []
        
        with torch.no_grad():
            for batch in data_loader:
                if isinstance(batch, dict):
                    images = batch['image'].to(self.device)
                    tabular = batch['tabular'].to(self.device)
                    
                    if hasattr(self.model, 'image_encoder'):
                        output = self.model(images, tabular)
                    else:
                        output = self.model(tabular)
                    
                    predictions.extend(output.cpu().numpy().flatten())
                    
                    if 'target' in batch:
                        targets.extend(batch['target'].numpy().flatten())
                        
                else:
                    features = batch[0].to(self.device)
                    output = self.model(features)
                    predictions.extend(output.cpu().numpy().flatten())
                    
                    if len(batch) > 1:
                        targets.extend(batch[1].numpy().flatten())
        
        return np.array(predictions), np.array(targets) if targets else None

def create_data_loaders(train_dataset, val_dataset, test_dataset=None, 
                       batch_size: int = 32, num_workers: int = 4) -> Dict[str, DataLoader]:
    """Create data loaders for training"""
    
    loaders = {}
    
    # Training loader with shuffling
    loaders['train'] = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=num_workers,
        pin_memory=True
    )
    
    # Validation loader
    loaders['val'] = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=num_workers,
        pin_memory=True
    )
    
    # Test loader (optional)
    if test_dataset is not None:
        loaders['test'] = DataLoader(
            test_dataset, 
            batch_size=batch_size, 
            shuffle=False, 
            num_workers=num_workers,
            pin_memory=True
        )
    
    return loaders

def load_model_checkpoint(model: nn.Module, checkpoint_path: str) -> Dict:
    """Load model from checkpoint"""
    
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    
    logger.info(f"Loaded model from {checkpoint_path}")
    logger.info(f"Checkpoint epoch: {checkpoint.get('epoch', 'unknown')}")
    logger.info(f"Checkpoint val loss: {checkpoint.get('val_loss', 'unknown')}")
    
    return checkpoint