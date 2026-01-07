"""
Configuration management for the property valuation project
"""

import os
import yaml
from pathlib import Path
from typing import Dict, Any, Optional
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)

@dataclass
class ImageConfig:
    """Configuration for image processing"""
    width: int = 224
    height: int = 224
    zoom: int = 18
    format: str = "jpg"

@dataclass
class TrainingConfig:
    """Configuration for model training"""
    batch_size: int = 32
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    num_epochs: int = 100
    early_stopping_patience: int = 15
    scheduler_type: str = "reduce_on_plateau"
    optimizer: str = "adamw"

@dataclass
class ModelConfig:
    """Configuration for model architecture"""
    image_architecture: str = "resnet50"
    image_feature_dim: int = 512
    tabular_feature_dim: int = 128
    fusion_method: str = "concat"
    dropout_rate: float = 0.2

class ConfigManager:
    """Manages configuration loading and access"""
    
    def __init__(self, config_path: Optional[str] = None):
        self.config_path = config_path or "config/config.yaml"
        self.config = self._load_config()
        
    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from YAML file"""
        try:
            config_file = Path(self.config_path)
            if not config_file.exists():
                logger.warning(f"Config file {self.config_path} not found, using defaults")
                return self._get_default_config()
                
            with open(config_file, 'r') as f:
                config = yaml.safe_load(f)
                
            # Resolve environment variables
            config = self._resolve_env_vars(config)
            
            logger.info(f"Loaded configuration from {self.config_path}")
            return config
            
        except Exception as e:
            logger.error(f"Error loading config: {e}")
            return self._get_default_config()
    
    def _resolve_env_vars(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """Resolve environment variables in configuration"""
        def resolve_dict(d):
            if isinstance(d, dict):
                return {k: resolve_dict(v) for k, v in d.items()}
            elif isinstance(d, list):
                return [resolve_dict(item) for item in d]
            elif isinstance(d, str) and d.startswith("${") and d.endswith("}"):
                env_var = d[2:-1]
                return os.getenv(env_var, d)
            else:
                return d
        
        return resolve_dict(config)
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Get default configuration"""
        return {
            "training": {
                "batch_size": 32,
                "learning_rate": 0.001,
                "weight_decay": 0.0001,
                "num_epochs": 100,
                "early_stopping_patience": 15,
                "scheduler_type": "reduce_on_plateau",
                "optimizer": "adamw"
            },
            "model": {
                "image_architecture": "resnet50",
                "image_feature_dim": 512,
                "tabular_feature_dim": 128,
                "fusion_method": "concat",
                "dropout_rate": 0.2
            },
            "data": {
                "validation_split": 0.2,
                "random_state": 42,
                "image_config": {
                    "width": 224,
                    "height": 224,
                    "zoom": 18,
                    "format": "jpg"
                }
            },
            "hardware": {
                "device": "auto",
                "num_workers": 4,
                "pin_memory": True
            }
        }
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get configuration value using dot notation"""
        keys = key.split('.')
        value = self.config
        
        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            return default
    
    def get_training_config(self) -> TrainingConfig:
        """Get training configuration as dataclass"""
        training_dict = self.get("training", {})
        return TrainingConfig(**training_dict)
    
    def get_model_config(self) -> ModelConfig:
        """Get model configuration as dataclass"""
        model_dict = self.get("model", {})
        return ModelConfig(**model_dict)
    
    def get_image_config(self) -> ImageConfig:
        """Get image configuration as dataclass"""
        image_dict = self.get("data.image_config", {})
        return ImageConfig(**image_dict)
    
    def update(self, key: str, value: Any):
        """Update configuration value"""
        keys = key.split('.')
        config = self.config
        
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        
        config[keys[-1]] = value
    
    def save(self, path: Optional[str] = None):
        """Save current configuration to file"""
        save_path = path or self.config_path
        
        with open(save_path, 'w') as f:
            yaml.dump(self.config, f, default_flow_style=False)
        
        logger.info(f"Configuration saved to {save_path}")

def get_api_keys() -> Dict[str, Optional[str]]:
    """Get API keys from environment variables"""
    return {
        "google_maps": os.getenv("GOOGLE_MAPS_API_KEY"),
        "mapbox": os.getenv("MAPBOX_ACCESS_TOKEN")
    }

def setup_directories(config: ConfigManager):
    """Create necessary directories based on configuration"""
    directories = [
        "data",
        "data/raw", 
        "data/processed",
        "data/images",
        "models",
        "results",
        "results/explanations",
        "logs"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
    
    logger.info("Created project directories")

def validate_config(config: ConfigManager) -> bool:
    """Validate configuration values"""
    errors = []
    
    # Validate training config
    batch_size = config.get("training.batch_size")
    if batch_size and (batch_size < 1 or batch_size > 512):
        errors.append("batch_size must be between 1 and 512")
    
    learning_rate = config.get("training.learning_rate")
    if learning_rate and (learning_rate <= 0 or learning_rate > 1):
        errors.append("learning_rate must be between 0 and 1")
    
    # Validate model config
    image_arch = config.get("model.image_architecture")
    valid_archs = ["resnet50", "efficientnet_b0", "densenet121"]
    if image_arch and image_arch not in valid_archs:
        errors.append(f"image_architecture must be one of {valid_archs}")
    
    fusion_method = config.get("model.fusion_method") 
    valid_fusion = ["concat", "attention", "bilinear"]
    if fusion_method and fusion_method not in valid_fusion:
        errors.append(f"fusion_method must be one of {valid_fusion}")
    
    # Validate image config
    image_size = config.get("data.image_config.width")
    if image_size and (image_size < 64 or image_size > 1024):
        errors.append("image width/height must be between 64 and 1024")
    
    if errors:
        for error in errors:
            logger.error(f"Configuration error: {error}")
        return False
    
    logger.info("Configuration validation passed")
    return True

# Global config instance
_config = None

def get_config(config_path: Optional[str] = None) -> ConfigManager:
    """Get global configuration instance"""
    global _config
    if _config is None:
        _config = ConfigManager(config_path)
        setup_directories(_config)
        validate_config(_config)
    return _config

if __name__ == "__main__":
    # Test configuration loading
    config = get_config()
    print("Training config:", config.get_training_config())
    print("Model config:", config.get_model_config()) 
    print("Image config:", config.get_image_config())
    print("API keys available:", get_api_keys())