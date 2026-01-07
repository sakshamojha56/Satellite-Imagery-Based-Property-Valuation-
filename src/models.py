"""
Neural network architectures for multimodal property valuation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from typing import Dict, List, Optional, Tuple
import numpy as np

class CNNFeatureExtractor(nn.Module):
    """
    CNN-based feature extractor for satellite images
    """
    
    def __init__(self, 
                 architecture: str = 'resnet50',
                 pretrained: bool = True,
                 feature_dim: int = 512,
                 dropout_rate: float = 0.2):
        """
        Args:
            architecture: Backbone architecture ('resnet50', 'efficientnet', 'densenet121')
            pretrained: Whether to use pretrained weights
            feature_dim: Output feature dimension
            dropout_rate: Dropout rate for regularization
        """
        super(CNNFeatureExtractor, self).__init__()
        
        self.architecture = architecture
        self.feature_dim = feature_dim
        
        # Create backbone
        if architecture == 'resnet50':
            self.backbone = models.resnet50(pretrained=pretrained)
            backbone_features = 2048
            # Remove final classification layer
            self.backbone = nn.Sequential(*list(self.backbone.children())[:-1])
            
        elif architecture == 'efficientnet_b0':
            self.backbone = models.efficientnet_b0(pretrained=pretrained)
            backbone_features = 1280
            self.backbone = nn.Sequential(*list(self.backbone.children())[:-1])
            
        elif architecture == 'densenet121':
            self.backbone = models.densenet121(pretrained=pretrained)
            backbone_features = 1024
            self.backbone = nn.Sequential(*list(self.backbone.children())[:-1])
            
        else:
            raise ValueError(f"Unsupported architecture: {architecture}")
        
        # Feature projection
        self.feature_projector = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(backbone_features, feature_dim * 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(feature_dim * 2, feature_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate)
        )
    
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: Input images (B, 3, H, W)
            
        Returns:
            Image features (B, feature_dim)
        """
        # Extract backbone features
        backbone_features = self.backbone(x)
        
        # Project to desired dimension
        features = self.feature_projector(backbone_features)
        
        return features

class TabularMLP(nn.Module):
    """
    Multi-layer perceptron for tabular data processing
    """
    
    def __init__(self,
                 input_dim: int,
                 hidden_dims: List[int] = [256, 128, 64],
                 output_dim: int = 128,
                 dropout_rate: float = 0.3,
                 batch_norm: bool = True):
        """
        Args:
            input_dim: Input feature dimension
            hidden_dims: List of hidden layer dimensions
            output_dim: Output feature dimension
            dropout_rate: Dropout rate
            batch_norm: Whether to use batch normalization
        """
        super(TabularMLP, self).__init__()
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        
        # Build layers
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            if batch_norm:
                layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Dropout(dropout_rate))
            prev_dim = hidden_dim
        
        # Final layer
        layers.append(nn.Linear(prev_dim, output_dim))
        layers.append(nn.ReLU(inplace=True))
        
        self.mlp = nn.Sequential(*layers)
    
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: Tabular features (B, input_dim)
            
        Returns:
            Processed tabular features (B, output_dim)
        """
        return self.mlp(x)

class MultimodalFusionModel(nn.Module):
    """
    Multimodal fusion model combining image and tabular data
    """
    
    def __init__(self,
                 tabular_input_dim: int,
                 image_architecture: str = 'resnet50',
                 image_feature_dim: int = 512,
                 tabular_feature_dim: int = 128,
                 fusion_method: str = 'concat',
                 hidden_dims: List[int] = [256, 128],
                 dropout_rate: float = 0.2):
        """
        Args:
            tabular_input_dim: Number of tabular features
            image_architecture: CNN architecture for image processing
            image_feature_dim: Dimension of image features
            tabular_feature_dim: Dimension of processed tabular features
            fusion_method: How to combine features ('concat', 'attention', 'bilinear')
            hidden_dims: Hidden dimensions for final MLP
            dropout_rate: Dropout rate
        """
        super(MultimodalFusionModel, self).__init__()
        
        self.fusion_method = fusion_method
        
        # Image feature extractor
        self.image_encoder = CNNFeatureExtractor(
            architecture=image_architecture,
            feature_dim=image_feature_dim,
            dropout_rate=dropout_rate
        )
        
        # Tabular feature processor
        self.tabular_encoder = TabularMLP(
            input_dim=tabular_input_dim,
            output_dim=tabular_feature_dim,
            dropout_rate=dropout_rate
        )
        
        # Fusion layer
        if fusion_method == 'concat':
            fusion_dim = image_feature_dim + tabular_feature_dim
            self.fusion_layer = nn.Identity()
            
        elif fusion_method == 'attention':
            fusion_dim = image_feature_dim + tabular_feature_dim
            self.image_attention = nn.MultiheadAttention(
                embed_dim=image_feature_dim, 
                num_heads=8, 
                dropout=dropout_rate
            )
            self.tabular_attention = nn.MultiheadAttention(
                embed_dim=tabular_feature_dim, 
                num_heads=4, 
                dropout=dropout_rate
            )
            
        elif fusion_method == 'bilinear':
            fusion_dim = image_feature_dim  # Output dimension after bilinear
            self.bilinear = nn.Bilinear(
                image_feature_dim, 
                tabular_feature_dim, 
                image_feature_dim
            )
            
        else:
            raise ValueError(f"Unsupported fusion method: {fusion_method}")
        
        # Final prediction layers
        final_layers = []
        prev_dim = fusion_dim
        
        for hidden_dim in hidden_dims:
            final_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout_rate)
            ])
            prev_dim = hidden_dim
        
        # Output layer
        final_layers.append(nn.Linear(prev_dim, 1))
        
        self.final_mlp = nn.Sequential(*final_layers)
    
    def forward(self, image, tabular):
        """
        Forward pass
        
        Args:
            image: Image tensor (B, 3, H, W)
            tabular: Tabular features (B, tabular_dim)
            
        Returns:
            Price predictions (B, 1)
        """
        # Extract features
        image_features = self.image_encoder(image)
        tabular_features = self.tabular_encoder(tabular)
        
        # Fusion
        if self.fusion_method == 'concat':
            fused_features = torch.cat([image_features, tabular_features], dim=1)
            
        elif self.fusion_method == 'attention':
            # Cross-attention between image and tabular features
            img_feat_expanded = image_features.unsqueeze(0)  # (1, B, D)
            tab_feat_expanded = tabular_features.unsqueeze(0)  # (1, B, D)
            
            # Self-attention on each modality
            img_attended, _ = self.image_attention(img_feat_expanded, img_feat_expanded, img_feat_expanded)
            tab_attended, _ = self.tabular_attention(tab_feat_expanded, tab_feat_expanded, tab_feat_expanded)
            
            img_attended = img_attended.squeeze(0)  # (B, D)
            tab_attended = tab_attended.squeeze(0)  # (B, D)
            
            fused_features = torch.cat([img_attended, tab_attended], dim=1)
            
        elif self.fusion_method == 'bilinear':
            fused_features = self.bilinear(image_features, tabular_features)
        
        # Final prediction
        output = self.final_mlp(fused_features)
        
        return output

class TabularOnlyModel(nn.Module):
    """
    Baseline model using only tabular features
    """
    
    def __init__(self,
                 input_dim: int,
                 hidden_dims: List[int] = [512, 256, 128, 64],
                 dropout_rate: float = 0.3):
        super(TabularOnlyModel, self).__init__()
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout_rate)
            ])
            prev_dim = hidden_dim
        
        # Output layer
        layers.append(nn.Linear(prev_dim, 1))
        
        self.mlp = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.mlp(x)

class ImageOnlyModel(nn.Module):
    """
    Model using only image features
    """
    
    def __init__(self,
                 architecture: str = 'resnet50',
                 hidden_dims: List[int] = [256, 128],
                 dropout_rate: float = 0.2):
        super(ImageOnlyModel, self).__init__()
        
        # Image encoder
        self.image_encoder = CNNFeatureExtractor(
            architecture=architecture,
            feature_dim=512,
            dropout_rate=dropout_rate
        )
        
        # Prediction head
        layers = []
        prev_dim = 512
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout_rate)
            ])
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, 1))
        
        self.prediction_head = nn.Sequential(*layers)
    
    def forward(self, x):
        features = self.image_encoder(x)
        return self.prediction_head(features)

# Utility functions for model management

def create_model(model_type: str, 
                 tabular_input_dim: Optional[int] = None,
                 **kwargs) -> nn.Module:
    """
    Factory function to create models
    """
    if model_type == 'multimodal':
        if tabular_input_dim is None:
            raise ValueError("tabular_input_dim required for multimodal model")
        return MultimodalFusionModel(tabular_input_dim=tabular_input_dim, **kwargs)
    
    elif model_type == 'tabular_only':
        if tabular_input_dim is None:
            raise ValueError("tabular_input_dim required for tabular model")
        return TabularOnlyModel(input_dim=tabular_input_dim, **kwargs)
    
    elif model_type == 'image_only':
        return ImageOnlyModel(**kwargs)
    
    else:
        raise ValueError(f"Unknown model type: {model_type}")

def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters in model"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def freeze_backbone(model: nn.Module) -> None:
    """Freeze backbone weights for fine-tuning"""
    if hasattr(model, 'image_encoder') and hasattr(model.image_encoder, 'backbone'):
        for param in model.image_encoder.backbone.parameters():
            param.requires_grad = False

def unfreeze_backbone(model: nn.Module) -> None:
    """Unfreeze backbone weights"""
    if hasattr(model, 'image_encoder') and hasattr(model.image_encoder, 'backbone'):
        for param in model.image_encoder.backbone.parameters():
            param.requires_grad = True