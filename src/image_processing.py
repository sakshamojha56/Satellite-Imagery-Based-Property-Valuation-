"""
Image processing utilities for satellite imagery analysis
"""

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import pandas as pd
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Union
import albumentations as A
from albumentations.pytorch import ToTensorV2
import logging

logger = logging.getLogger(__name__)

class SatelliteImageDataset(Dataset):
    """
    PyTorch Dataset for satellite images and tabular property data
    """
    
    def __init__(self, 
                 image_paths: List[str],
                 tabular_features: np.ndarray,
                 targets: Optional[np.ndarray] = None,
                 image_size: Tuple[int, int] = (224, 224),
                 augmentations: Optional[A.Compose] = None,
                 is_training: bool = True):
        """
        Args:
            image_paths: List of paths to satellite images
            tabular_features: Numpy array of tabular features
            targets: Target prices (None for test set)
            image_size: Target image size (height, width)
            augmentations: Albumentations augmentation pipeline
            is_training: Whether this is training data
        """
        self.image_paths = image_paths
        self.tabular_features = tabular_features
        self.targets = targets
        self.image_size = image_size
        self.augmentations = augmentations
        self.is_training = is_training
        
        # Basic transforms
        self.base_transforms = A.Compose([
            A.Resize(height=image_size[0], width=image_size[1]),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])
        
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        # Load image
        image_path = self.image_paths[idx]
        
        try:
            image = cv2.imread(image_path)
            if image is None:
                # Create dummy image if loading fails
                image = np.zeros((self.image_size[0], self.image_size[1], 3), dtype=np.uint8)
            else:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        except Exception as e:
            logger.warning(f"Error loading image {image_path}: {e}")
            image = np.zeros((self.image_size[0], self.image_size[1], 3), dtype=np.uint8)
        
        # Apply augmentations
        if self.is_training and self.augmentations:
            augmented = self.augmentations(image=image)
            image = augmented['image']
        else:
            transformed = self.base_transforms(image=image)
            image = transformed['image']
        
        # Get tabular features
        tabular = torch.FloatTensor(self.tabular_features[idx])
        
        # Prepare return data
        sample = {
            'image': image,
            'tabular': tabular,
            'idx': idx
        }
        
        if self.targets is not None:
            sample['target'] = torch.FloatTensor([self.targets[idx]])
        
        return sample

def get_augmentations(image_size: Tuple[int, int] = (224, 224)) -> A.Compose:
    """
    Create augmentation pipeline for training satellite images
    """
    return A.Compose([
        A.Resize(height=image_size[0], width=image_size[1]),
        
        # Geometric augmentations
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.3),
        A.RandomRotate90(p=0.5),
        A.ShiftScaleRotate(
            shift_limit=0.1, 
            scale_limit=0.1, 
            rotate_limit=15, 
            p=0.5
        ),
        
        # Color augmentations
        A.RandomBrightnessContrast(
            brightness_limit=0.2, 
            contrast_limit=0.2, 
            p=0.5
        ),
        A.HueSaturationValue(
            hue_shift_limit=10, 
            sat_shift_limit=20, 
            val_shift_limit=10, 
            p=0.3
        ),
        A.RandomGamma(gamma_limit=(80, 120), p=0.3),
        
        # Weather/atmospheric effects
        A.GaussNoise(var_limit=(10, 30), p=0.2),
        A.GaussianBlur(blur_limit=3, p=0.2),
        A.RandomShadow(p=0.2),
        
        # Normalization
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])

def extract_color_features(image_path: str) -> Dict[str, float]:
    """
    Extract color-based features from satellite images
    """
    try:
        img = cv2.imread(image_path)
        if img is None:
            return {}
        
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Color statistics
        features = {}
        color_names = ['red', 'green', 'blue']
        
        for i, color in enumerate(color_names):
            channel = img_rgb[:, :, i]
            features.update({
                f'{color}_mean': np.mean(channel),
                f'{color}_std': np.std(channel),
                f'{color}_median': np.median(channel),
                f'{color}_min': np.min(channel),
                f'{color}_max': np.max(channel)
            })
        
        # Color ratios (vegetation indices)
        features['green_red_ratio'] = np.mean(img_rgb[:, :, 1]) / (np.mean(img_rgb[:, :, 0]) + 1e-6)
        features['green_blue_ratio'] = np.mean(img_rgb[:, :, 1]) / (np.mean(img_rgb[:, :, 2]) + 1e-6)
        
        # Normalized Difference Vegetation Index (NDVI) approximation
        red = img_rgb[:, :, 0].astype(float)
        nir_approx = img_rgb[:, :, 1].astype(float)  # Green as NIR approximation
        ndvi = (nir_approx - red) / (nir_approx + red + 1e-6)
        features['ndvi_approx'] = np.mean(ndvi)
        
        # Color diversity (entropy)
        hist_r = cv2.calcHist([img_rgb], [0], None, [256], [0, 256])
        hist_g = cv2.calcHist([img_rgb], [1], None, [256], [0, 256])
        hist_b = cv2.calcHist([img_rgb], [2], None, [256], [0, 256])
        
        def calculate_entropy(hist):
            hist = hist.flatten()
            hist = hist / (hist.sum() + 1e-6)
            entropy = -np.sum(hist * np.log2(hist + 1e-6))
            return entropy
        
        features['red_entropy'] = calculate_entropy(hist_r)
        features['green_entropy'] = calculate_entropy(hist_g)
        features['blue_entropy'] = calculate_entropy(hist_b)
        
        return features
        
    except Exception as e:
        logger.error(f"Error extracting color features from {image_path}: {e}")
        return {}

def extract_texture_features(image_path: str) -> Dict[str, float]:
    """
    Extract texture-based features using GLCM and LBP
    """
    try:
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return {}
        
        from skimage import feature
        from skimage.feature import graycomatrix, graycoprops
        
        features = {}
        
        # Local Binary Pattern
        lbp = feature.local_binary_pattern(img, 24, 8, method='uniform')
        lbp_hist, _ = np.histogram(lbp, bins=26, range=(0, 26))
        lbp_hist = lbp_hist.astype(float)
        lbp_hist /= (lbp_hist.sum() + 1e-6)
        
        # LBP statistics
        features['lbp_uniformity'] = np.sum(lbp_hist ** 2)
        features['lbp_entropy'] = -np.sum(lbp_hist * np.log2(lbp_hist + 1e-6))
        
        # GLCM features
        # Resize image for faster computation
        img_small = cv2.resize(img, (128, 128))
        
        # Calculate GLCM
        distances = [1, 2, 3]
        angles = [0, 45, 90, 135]
        
        glcm = graycomatrix(img_small, distances=distances, angles=angles, 
                          levels=256, symmetric=True, normed=True)
        
        # GLCM properties
        properties = ['dissimilarity', 'correlation', 'homogeneity', 'energy']
        
        for prop in properties:
            prop_values = graycoprops(glcm, prop)
            features[f'glcm_{prop}_mean'] = np.mean(prop_values)
            features[f'glcm_{prop}_std'] = np.std(prop_values)
        
        # Edge density
        edges = cv2.Canny(img, 50, 150)
        features['edge_density'] = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])
        
        # Gradient statistics
        grad_x = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
        gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        
        features['gradient_mean'] = np.mean(gradient_magnitude)
        features['gradient_std'] = np.std(gradient_magnitude)
        
        return features
        
    except Exception as e:
        logger.error(f"Error extracting texture features from {image_path}: {e}")
        return {}

def extract_spatial_features(image_path: str) -> Dict[str, float]:
    """
    Extract spatial pattern features from satellite images
    """
    try:
        img = cv2.imread(image_path)
        if img is None:
            return {}
        
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        features = {}
        
        # Detect buildings/structures using contours
        edges = cv2.Canny(img_gray, 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            # Building density features
            total_area = img_gray.shape[0] * img_gray.shape[1]
            contour_areas = [cv2.contourArea(c) for c in contours if cv2.contourArea(c) > 50]
            
            features['building_count'] = len(contour_areas)
            features['building_density'] = sum(contour_areas) / total_area if contour_areas else 0
            features['avg_building_size'] = np.mean(contour_areas) if contour_areas else 0
            features['building_size_std'] = np.std(contour_areas) if contour_areas else 0
            
            # Regularity features
            rectangularities = []
            for contour in contours:
                if cv2.contourArea(contour) > 100:
                    # Fit bounding rectangle
                    rect_area = cv2.boundingRect(contour)
                    rect_area_val = rect_area[2] * rect_area[3]
                    contour_area = cv2.contourArea(contour)
                    if rect_area_val > 0:
                        rectangularities.append(contour_area / rect_area_val)
            
            features['avg_rectangularity'] = np.mean(rectangularities) if rectangularities else 0
        else:
            features.update({
                'building_count': 0,
                'building_density': 0,
                'avg_building_size': 0,
                'building_size_std': 0,
                'avg_rectangularity': 0
            })
        
        # Green space detection (simple approach)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        
        # Define range for green colors
        lower_green = np.array([35, 40, 40])
        upper_green = np.array([85, 255, 255])
        
        green_mask = cv2.inRange(hsv, lower_green, upper_green)
        green_ratio = np.sum(green_mask > 0) / (green_mask.shape[0] * green_mask.shape[1])
        features['green_space_ratio'] = green_ratio
        
        # Water detection (blue areas)
        lower_blue = np.array([100, 50, 50])
        upper_blue = np.array([130, 255, 255])
        
        blue_mask = cv2.inRange(hsv, lower_blue, upper_blue)
        water_ratio = np.sum(blue_mask > 0) / (blue_mask.shape[0] * blue_mask.shape[1])
        features['water_ratio'] = water_ratio
        
        # Road/pavement detection (gray areas)
        lower_gray = np.array([0, 0, 50])
        upper_gray = np.array([180, 30, 200])
        
        gray_mask = cv2.inRange(hsv, lower_gray, upper_gray)
        pavement_ratio = np.sum(gray_mask > 0) / (gray_mask.shape[0] * gray_mask.shape[1])
        features['pavement_ratio'] = pavement_ratio
        
        return features
        
    except Exception as e:
        logger.error(f"Error extracting spatial features from {image_path}: {e}")
        return {}

def create_image_feature_extractor(image_paths: List[str], 
                                 output_file: Optional[str] = None) -> pd.DataFrame:
    """
    Extract comprehensive features from all images
    """
    all_features = []
    
    for i, image_path in enumerate(image_paths):
        if i % 100 == 0:
            logger.info(f"Processing image {i+1}/{len(image_paths)}")
        
        features = {'image_path': image_path}
        
        # Extract different types of features
        color_features = extract_color_features(image_path)
        texture_features = extract_texture_features(image_path)
        spatial_features = extract_spatial_features(image_path)
        
        # Combine all features
        features.update(color_features)
        features.update(texture_features)
        features.update(spatial_features)
        
        all_features.append(features)
    
    # Create DataFrame
    features_df = pd.DataFrame(all_features)
    
    # Handle missing values
    numeric_columns = features_df.select_dtypes(include=[np.number]).columns
    features_df[numeric_columns] = features_df[numeric_columns].fillna(0)
    
    # Save if output file specified
    if output_file:
        features_df.to_csv(output_file, index=False)
        logger.info(f"Saved image features to {output_file}")
    
    return features_df

def validate_images(image_paths: List[str]) -> Tuple[List[str], List[int]]:
    """
    Validate image paths and return valid paths with their indices
    """
    valid_paths = []
    valid_indices = []
    
    for i, path in enumerate(image_paths):
        try:
            if Path(path).exists():
                # Try to load the image
                img = cv2.imread(path)
                if img is not None and img.shape[0] > 0 and img.shape[1] > 0:
                    valid_paths.append(path)
                    valid_indices.append(i)
        except Exception as e:
            logger.warning(f"Invalid image at index {i}: {path} - {e}")
    
    logger.info(f"Found {len(valid_paths)}/{len(image_paths)} valid images")
    return valid_paths, valid_indices