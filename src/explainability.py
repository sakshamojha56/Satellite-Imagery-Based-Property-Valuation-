"""
Explainability utilities using Grad-CAM and other visualization techniques
"""

import torch
import torch.nn.functional as F
import numpy as np
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple, Union
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

class GradCAM:
    """
    Gradient-weighted Class Activation Mapping for CNN explanations
    """
    
    def __init__(self, model: torch.nn.Module, target_layers: List[str]):
        """
        Args:
            model: PyTorch model
            target_layers: List of layer names to compute gradients for
        """
        self.model = model
        self.target_layers = target_layers
        self.gradients = {}
        self.activations = {}
        self.hooks = []
        
        self._register_hooks()
    
    def _register_hooks(self):
        """Register forward and backward hooks"""
        
        def forward_hook(module, input, output):
            layer_name = self._get_layer_name(module)
            if layer_name in self.target_layers:
                self.activations[layer_name] = output
        
        def backward_hook(module, grad_input, grad_output):
            layer_name = self._get_layer_name(module)
            if layer_name in self.target_layers:
                self.gradients[layer_name] = grad_output[0]
        
        # Register hooks for all modules
        for name, module in self.model.named_modules():
            if name in self.target_layers:
                self.hooks.append(module.register_forward_hook(forward_hook))
                self.hooks.append(module.register_backward_hook(backward_hook))
    
    def _get_layer_name(self, module):
        """Get the name of a module"""
        for name, mod in self.model.named_modules():
            if mod is module:
                return name
        return None
    
    def generate_cam(self, 
                     image: torch.Tensor, 
                     tabular: Optional[torch.Tensor] = None,
                     target_layer: Optional[str] = None) -> np.ndarray:
        """
        Generate Class Activation Map
        
        Args:
            image: Input image tensor (1, C, H, W)
            tabular: Tabular features (optional)
            target_layer: Specific layer to use (defaults to last in list)
            
        Returns:
            Grad-CAM heatmap as numpy array
        """
        
        if target_layer is None:
            target_layer = self.target_layers[-1]
        
        # Ensure gradients are enabled
        image.requires_grad_(True)
        
        # Forward pass
        if tabular is not None:
            # Multimodal model
            output = self.model(image, tabular)
        else:
            # Image-only model
            output = self.model(image)
        
        # Get the prediction
        prediction = output.squeeze()
        
        # Backward pass
        self.model.zero_grad()
        prediction.backward(retain_graph=True)
        
        # Get gradients and activations
        if target_layer not in self.gradients or target_layer not in self.activations:
            logger.warning(f"Layer {target_layer} not found in gradients/activations")
            return np.zeros((224, 224))
        
        gradients = self.gradients[target_layer]
        activations = self.activations[target_layer]
        
        # Compute weights (global average pooling of gradients)
        weights = torch.mean(gradients, dim=(2, 3), keepdim=True)
        
        # Weighted combination of activation maps
        cam = torch.sum(weights * activations, dim=1).squeeze()
        
        # ReLU to keep only positive influences
        cam = F.relu(cam)
        
        # Normalize to 0-1
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        
        # Resize to input image size
        cam = F.interpolate(
            cam.unsqueeze(0).unsqueeze(0),
            size=(image.shape[-2], image.shape[-1]),
            mode='bilinear',
            align_corners=False
        ).squeeze().detach().cpu().numpy()
        
        return cam
    
    def visualize_cam(self, 
                      original_image: np.ndarray,
                      cam: np.ndarray,
                      alpha: float = 0.5,
                      colormap: str = 'jet') -> np.ndarray:
        """
        Create overlay visualization of Grad-CAM
        
        Args:
            original_image: Original image as numpy array (H, W, 3)
            cam: Grad-CAM heatmap (H, W)
            alpha: Blending factor
            colormap: Matplotlib colormap name
            
        Returns:
            Overlay visualization
        """
        
        # Normalize original image
        if original_image.max() > 1:
            original_image = original_image / 255.0
        
        # Apply colormap to CAM
        colormap_func = plt.cm.get_cmap(colormap)
        cam_colored = colormap_func(cam)[..., :3]  # Remove alpha channel
        
        # Blend with original image
        overlay = alpha * cam_colored + (1 - alpha) * original_image
        
        return (overlay * 255).astype(np.uint8)
    
    def cleanup(self):
        """Remove registered hooks"""
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()

class PropertyValuationExplainer:
    """
    Comprehensive explainer for property valuation models
    """
    
    def __init__(self, model: torch.nn.Module, device: torch.device):
        self.model = model
        self.device = device
        self.model.eval()
        
        # Initialize Grad-CAM for multimodal models
        if hasattr(model, 'image_encoder'):
            # Find convolutional layers in the image encoder
            conv_layers = []
            for name, module in model.image_encoder.named_modules():
                if isinstance(module, (torch.nn.Conv2d, torch.nn.AdaptiveAvgPool2d)):
                    conv_layers.append(f"image_encoder.{name}")
            
            if conv_layers:
                # Use the last few layers
                target_layers = conv_layers[-3:] if len(conv_layers) >= 3 else conv_layers
                self.gradcam = GradCAM(model, target_layers)
            else:
                self.gradcam = None
        else:
            self.gradcam = None
    
    def explain_prediction(self, 
                          image_path: str,
                          tabular_features: np.ndarray,
                          save_dir: str = "results/explanations") -> Dict:
        """
        Generate comprehensive explanation for a single prediction
        
        Args:
            image_path: Path to satellite image
            tabular_features: Tabular features for the property
            save_dir: Directory to save visualizations
            
        Returns:
            Dictionary containing explanation results
        """
        
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # Load and preprocess image
        original_image = cv2.imread(image_path)
        if original_image is None:
            logger.error(f"Could not load image: {image_path}")
            return {}
        
        original_image_rgb = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
        
        # Prepare tensors
        from torchvision import transforms
        transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        image_tensor = transform(original_image_rgb).unsqueeze(0).to(self.device)
        tabular_tensor = torch.FloatTensor(tabular_features).unsqueeze(0).to(self.device)
        
        # Get prediction
        with torch.no_grad():
            if hasattr(self.model, 'image_encoder'):
                prediction = self.model(image_tensor, tabular_tensor).item()
            else:
                # Tabular only model
                prediction = self.model(tabular_tensor).item()
        
        results = {
            'prediction': prediction,
            'image_path': image_path,
            'tabular_features': tabular_features
        }
        
        # Generate Grad-CAM if available
        if self.gradcam is not None:
            try:
                cam = self.gradcam.generate_cam(image_tensor, tabular_tensor)
                
                # Create visualization
                resized_image = cv2.resize(original_image_rgb, (224, 224))
                overlay = self.gradcam.visualize_cam(resized_image, cam)
                
                # Save visualizations
                property_id = Path(image_path).stem
                
                # Save original, CAM, and overlay
                plt.figure(figsize=(15, 5))
                
                plt.subplot(1, 3, 1)
                plt.imshow(resized_image)
                plt.title('Original Satellite Image')
                plt.axis('off')
                
                plt.subplot(1, 3, 2)
                plt.imshow(cam, cmap='jet')
                plt.title('Grad-CAM Heatmap')
                plt.axis('off')
                
                plt.subplot(1, 3, 3)
                plt.imshow(overlay)
                plt.title('Grad-CAM Overlay')
                plt.axis('off')
                
                plt.suptitle(f'Property {property_id} - Predicted Price: ${prediction:,.0f}')
                plt.tight_layout()
                plt.savefig(save_dir / f'{property_id}_gradcam.png', dpi=300, bbox_inches='tight')
                plt.close()
                
                results['gradcam'] = {
                    'heatmap': cam,
                    'overlay': overlay,
                    'visualization_saved': str(save_dir / f'{property_id}_gradcam.png')
                }
                
            except Exception as e:
                logger.error(f"Error generating Grad-CAM: {e}")
        
        return results
    
    def analyze_feature_importance(self, 
                                  tabular_features: np.ndarray,
                                  feature_names: List[str],
                                  save_dir: str = "results/explanations") -> Dict:
        """
        Analyze importance of tabular features using permutation importance
        
        Args:
            tabular_features: Tabular features matrix
            feature_names: Names of features
            save_dir: Directory to save results
            
        Returns:
            Feature importance results
        """
        
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # Get baseline predictions
        tabular_tensor = torch.FloatTensor(tabular_features).to(self.device)
        
        with torch.no_grad():
            if hasattr(self.model, 'tabular_encoder'):
                # Extract tabular part of multimodal model
                baseline_features = self.model.tabular_encoder(tabular_tensor)
                baseline_predictions = self.model.final_mlp(
                    torch.cat([torch.zeros(baseline_features.shape[0], 512).to(self.device), 
                              baseline_features], dim=1)
                ).squeeze().cpu().numpy()
            else:
                # Tabular-only model
                baseline_predictions = self.model(tabular_tensor).squeeze().cpu().numpy()
        
        # Calculate permutation importance
        importance_scores = []
        
        for i, feature_name in enumerate(feature_names):
            # Create permuted version
            permuted_features = tabular_features.copy()
            np.random.shuffle(permuted_features[:, i])  # Shuffle specific feature
            
            permuted_tensor = torch.FloatTensor(permuted_features).to(self.device)
            
            with torch.no_grad():
                if hasattr(self.model, 'tabular_encoder'):
                    permuted_feat = self.model.tabular_encoder(permuted_tensor)
                    permuted_predictions = self.model.final_mlp(
                        torch.cat([torch.zeros(permuted_feat.shape[0], 512).to(self.device), 
                                  permuted_feat], dim=1)
                    ).squeeze().cpu().numpy()
                else:
                    permuted_predictions = self.model(permuted_tensor).squeeze().cpu().numpy()
            
            # Calculate importance as decrease in performance
            mse_baseline = np.mean((baseline_predictions - baseline_predictions.mean())**2)
            mse_permuted = np.mean((permuted_predictions - baseline_predictions)**2)
            
            importance = mse_permuted - mse_baseline
            importance_scores.append(importance)
        
        # Create feature importance plot
        feature_importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importance_scores
        }).sort_values('importance', ascending=True)
        
        plt.figure(figsize=(10, max(8, len(feature_names) * 0.3)))
        sns.barplot(data=feature_importance_df.tail(20), y='feature', x='importance')
        plt.title('Top 20 Feature Importance (Permutation)')
        plt.xlabel('Importance Score')
        plt.tight_layout()
        plt.savefig(save_dir / 'feature_importance.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        return {
            'feature_importance': feature_importance_df.to_dict('records'),
            'plot_saved': str(save_dir / 'feature_importance.png')
        }
    
    def generate_model_summary(self, 
                              predictions: np.ndarray,
                              actuals: Optional[np.ndarray] = None,
                              save_dir: str = "results/explanations") -> Dict:
        """
        Generate comprehensive model performance summary
        
        Args:
            predictions: Model predictions
            actuals: Actual values (if available)
            save_dir: Directory to save results
            
        Returns:
            Model summary results
        """
        
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        results = {
            'prediction_stats': {
                'count': len(predictions),
                'mean': float(np.mean(predictions)),
                'std': float(np.std(predictions)),
                'min': float(np.min(predictions)),
                'max': float(np.max(predictions)),
                'median': float(np.median(predictions))
            }
        }
        
        # Create prediction distribution plot
        plt.figure(figsize=(12, 8))
        
        if actuals is not None:
            # Performance metrics
            from src.training_utils import calculate_metrics
            metrics = calculate_metrics(actuals, predictions)
            results['performance_metrics'] = metrics
            
            # Scatter plot
            plt.subplot(2, 2, 1)
            plt.scatter(actuals, predictions, alpha=0.6)
            plt.plot([actuals.min(), actuals.max()], [actuals.min(), actuals.max()], 'r--', lw=2)
            plt.xlabel('Actual Price')
            plt.ylabel('Predicted Price')
            plt.title(f'Predictions vs Actuals (R² = {metrics["r2"]:.3f})')
            
            # Residuals plot
            plt.subplot(2, 2, 2)
            residuals = predictions - actuals
            plt.scatter(predictions, residuals, alpha=0.6)
            plt.axhline(y=0, color='r', linestyle='--')
            plt.xlabel('Predicted Price')
            plt.ylabel('Residuals')
            plt.title('Residual Plot')
            
            # Error distribution
            plt.subplot(2, 2, 3)
            plt.hist(residuals, bins=50, alpha=0.7)
            plt.xlabel('Residuals')
            plt.ylabel('Frequency')
            plt.title('Residual Distribution')
            
        else:
            plt.subplot(1, 2, 1)
        
        # Prediction distribution
        plt.subplot(2, 2, 4) if actuals is not None else plt.subplot(1, 2, 2)
        plt.hist(predictions, bins=50, alpha=0.7)
        plt.xlabel('Predicted Price')
        plt.ylabel('Frequency')
        plt.title('Prediction Distribution')
        
        plt.tight_layout()
        plt.savefig(save_dir / 'model_summary.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        results['summary_plot_saved'] = str(save_dir / 'model_summary.png')
        
        return results
    
    def cleanup(self):
        """Clean up resources"""
        if self.gradcam:
            self.gradcam.cleanup()

# Utility functions
import pandas as pd

def create_explanation_report(explainer: PropertyValuationExplainer,
                            sample_data: Dict,
                            save_path: str = "results/explanation_report.html") -> str:
    """
    Create comprehensive HTML report with explanations
    """
    
    html_content = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Property Valuation Model Explanations</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 40px; }}
            .section {{ margin-bottom: 30px; }}
            .image-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 20px; }}
            .card {{ border: 1px solid #ddd; padding: 15px; border-radius: 8px; }}
            .metric {{ display: inline-block; margin: 10px; padding: 10px; background: #f5f5f5; border-radius: 5px; }}
        </style>
    </head>
    <body>
        <h1>Property Valuation Model Explanations</h1>
        
        <div class="section">
            <h2>Model Performance Summary</h2>
            <div id="performance-metrics">
                <!-- Metrics will be inserted here -->
            </div>
        </div>
        
        <div class="section">
            <h2>Sample Predictions with Grad-CAM</h2>
            <div class="image-grid" id="gradcam-results">
                <!-- Grad-CAM visualizations will be inserted here -->
            </div>
        </div>
        
        <div class="section">
            <h2>Feature Importance Analysis</h2>
            <div id="feature-importance">
                <!-- Feature importance plots will be inserted here -->
            </div>
        </div>
    </body>
    </html>
    """
    
    with open(save_path, 'w') as f:
        f.write(html_content)
    
    logger.info(f"Explanation report saved to {save_path}")
    return save_path