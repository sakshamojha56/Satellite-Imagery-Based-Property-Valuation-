# Satellite Imagery-Based Property Valuation

A comprehensive multimodal machine learning pipeline that predicts property market values by combining satellite imagery analysis with tabular real estate data. This project implements state-of-the-art deep learning techniques for real estate valuation using computer vision and structured data fusion.

## 🏠 Project Overview

This system leverages satellite imagery and property characteristics to provide accurate property valuations through:

- **Satellite Image Analysis**: Automated acquisition and processing of satellite imagery using multiple API providers
- **Multimodal Learning**: Deep fusion of visual and tabular features using attention mechanisms
- **Explainable AI**: Grad-CAM visualizations and feature importance analysis for model interpretability
- **Production-Ready**: Robust error handling, logging, and configuration management

## 🚀 Features

### Core Capabilities
- **Multi-API Image Fetching**: Google Maps, Mapbox, and Esri API integration with fallback support
- **Advanced CNN Architectures**: ResNet50, EfficientNet-B0, and DenseNet121 implementations
- **Fusion Methods**: Concatenation, attention-based, and bilinear fusion approaches
- **Comprehensive Training Pipeline**: Early stopping, learning rate scheduling, and model checkpointing
- **Model Explainability**: Grad-CAM heatmaps and feature importance analysis
- **Geospatial Visualization**: Interactive maps with Folium integration

### Technical Stack
- **Deep Learning**: PyTorch 2.0+ with torchvision
- **Computer Vision**: OpenCV, PIL, Albumentations for augmentation
- **Geospatial**: GeoPandas, Folium for geographic analysis
- **Data Processing**: Pandas, NumPy, Scikit-learn
- **APIs**: Google Maps Static API, Mapbox Static API, Esri World Imagery
- **Visualization**: Matplotlib, Seaborn, Plotly

## 📁 Project Structure

```
Satellite-Imagery-Based-Property-Valuation/
├── README.md                    # Project documentation
├── requirements.txt             # Python dependencies
├── .env.template               # Environment variables template
├── config/
│   └── config.yaml             # System configuration
├── data/
│   ├── raw/                    # Raw CSV data files
│   ├── processed/              # Processed datasets
│   └── images/                 # Satellite images cache
├── src/
│   ├── __init__.py
│   ├── config.py               # Configuration management
│   ├── data_fetcher.py         # Satellite image acquisition
│   ├── image_processing.py     # Image datasets and preprocessing
│   ├── models.py               # Neural network architectures
│   ├── training_utils.py       # Training pipeline and utilities
│   └── explainability.py       # Model interpretability tools
├── notebooks/
│   ├── preprocessing.ipynb     # Data exploration and preprocessing
│   └── model_training.ipynb    # Complete training pipeline
├── models/                     # Trained model checkpoints
├── results/                    # Training results and metrics
│   └── explanations/           # Model explanation outputs
└── logs/                       # Application logs
```

## ⚡ Quick Start

### 1. Environment Setup

```bash
# Clone the repository
git clone <repository-url>
cd Satellite-Imagery-Based-Property-Valuation

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. API Configuration

Copy the environment template and add your API keys:

```bash
cp .env.template .env
```

Edit `.env` file with your API credentials:

```env
# Required: At least one API key needed for satellite image fetching
GOOGLE_MAPS_API_KEY=your_google_maps_api_key_here
MAPBOX_ACCESS_TOKEN=your_mapbox_token_here

# Training Configuration
BATCH_SIZE=32
LEARNING_RATE=0.001
NUM_EPOCHS=100
RANDOM_STATE=42
```

### 3. API Key Setup

#### Google Maps Static API
1. Go to [Google Cloud Console](https://console.cloud.google.com/)
2. Create a project and enable "Maps Static API"
3. Generate an API key with Maps Static API permissions
4. Add your key to `.env` as `GOOGLE_MAPS_API_KEY`

#### Mapbox Static Images API
1. Sign up at [Mapbox](https://account.mapbox.com/)
2. Get your default public token from account dashboard
3. Add your token to `.env` as `MAPBOX_ACCESS_TOKEN`

### 4. Data Preparation

Place your CSV files in the `data/raw/` directory:
- Training data: `train.csv`
- Testing data: `test.csv`

Required CSV columns:
```
latitude, longitude, property_type, bedrooms, bathrooms, square_feet, age, price
```

### 5. Run the Pipeline

Execute the complete training pipeline:

```python
# Start with data exploration and preprocessing
jupyter notebook notebooks/preprocessing.ipynb

# Then run the full training pipeline
jupyter notebook notebooks/model_training.ipynb
```

Or run programmatically:

```python
from src.config import get_config
from src.training_utils import PropertyValuationTrainer
from src.models import MultimodalFusionModel

# Load configuration
config = get_config()

# Initialize trainer
trainer = PropertyValuationTrainer(config)

# Train model
model, metrics = trainer.train_model(train_df, val_df)

# Generate predictions
predictions = trainer.predict(test_df)
```

## 🔧 Configuration

The system uses YAML-based configuration in `config/config.yaml`:

```yaml
# Training parameters
training:
  batch_size: 32
  learning_rate: 0.001
  num_epochs: 100
  early_stopping_patience: 15
  
# Model architecture
model:
  image_architecture: "resnet50"  # resnet50, efficientnet_b0, densenet121
  fusion_method: "attention"      # concat, attention, bilinear
  dropout_rate: 0.2
  
# Data processing
data:
  validation_split: 0.2
  image_config:
    width: 224
    height: 224
    zoom: 18
```

## 🤖 Model Architectures

### CNN Feature Extractors
- **ResNet50**: Deep residual networks for robust feature extraction
- **EfficientNet-B0**: Efficient and lightweight architecture
- **DenseNet121**: Dense connections for feature reuse

### Fusion Methods
- **Concatenation**: Simple feature concatenation
- **Attention**: Learned attention over image and tabular features  
- **Bilinear**: Bilinear pooling for feature interaction

### Training Features
- **Early Stopping**: Prevents overfitting with patience-based stopping
- **Learning Rate Scheduling**: Adaptive learning rate reduction
- **Model Checkpointing**: Automatic saving of best models
- **Mixed Precision**: Optional FP16 training for efficiency

## 📊 Model Explainability

The system provides comprehensive model interpretability:

### Grad-CAM Visualizations
```python
from src.explainability import PropertyValuationExplainer

explainer = PropertyValuationExplainer(model)
explanation = explainer.explain_prediction(image, tabular_features)

# Visualize attention heatmap
explainer.visualize_gradcam(explanation, save_path="explanation.jpg")
```

### Feature Importance
- SHAP values for tabular features
- Ablation studies for multimodal contributions
- Prediction confidence intervals

## 🗺️ Geospatial Analysis

Interactive mapping capabilities for data exploration:

```python
from src.data_fetcher import create_property_map

# Create interactive map with property locations
map_viz = create_property_map(
    properties_df,
    zoom_start=10,
    show_predictions=True
)
map_viz.save("property_map.html")
```

## 📈 Performance Monitoring

Training metrics and monitoring:

- **Loss Tracking**: MSE, MAE, and custom real estate metrics
- **Validation Monitoring**: Real-time validation performance
- **Learning Curves**: Automated plotting of training progress
- **Model Comparison**: Side-by-side architecture comparison

## 🔍 Data Pipeline

### Image Acquisition
```python
from src.data_fetcher import SatelliteImageFetcher

fetcher = SatelliteImageFetcher()
image_path = fetcher.fetch_image(
    latitude=40.7589, 
    longitude=-73.9851,
    zoom=18,
    width=224, 
    height=224
)
```

### Data Preprocessing
- Automated geocoding validation
- Missing data imputation strategies
- Feature scaling and normalization
- Train/validation/test splitting

### Image Processing
- Resize and normalization pipelines
- Data augmentation with Albumentations
- Batch processing for efficient training
- Quality validation and filtering

## 📋 API Usage Examples

### Complete Training Pipeline
```python
import pandas as pd
from src.config import get_config
from src.training_utils import PropertyValuationTrainer

# Load configuration
config = get_config("config/config.yaml")

# Load data
train_df = pd.read_csv("data/raw/train.csv")
test_df = pd.read_csv("data/raw/test.csv")

# Initialize trainer
trainer = PropertyValuationTrainer(config)

# Train multimodal model
model, history = trainer.train_model(train_df)

# Generate predictions with confidence intervals
predictions = trainer.predict_with_confidence(test_df)

# Create explanations
explanations = trainer.explain_predictions(test_df.head(10))
```

### Custom Model Training
```python
from src.models import MultimodalFusionModel, CNNFeatureExtractor
from src.image_processing import SatelliteImageDataset
import torch

# Create custom model
image_extractor = CNNFeatureExtractor(architecture="efficientnet_b0")
model = MultimodalFusionModel(
    image_extractor=image_extractor,
    tabular_input_dim=10,
    fusion_method="attention"
)

# Create dataset
dataset = SatelliteImageDataset(
    df=train_df,
    image_dir="data/images",
    transform=True
)

# Train with PyTorch
train_loader = torch.utils.data.DataLoader(dataset, batch_size=32)
# ... training loop
```

## 🚀 Advanced Features

### Ensemble Methods
```python
from src.training_utils import EnsembleTrainer

ensemble_trainer = EnsembleTrainer([
    "resnet50", "efficientnet_b0", "densenet121"
])
ensemble_model = ensemble_trainer.train_ensemble(train_df)
```

### Hyperparameter Optimization
```python
from src.training_utils import HyperparameterOptimizer

optimizer = HyperparameterOptimizer(
    search_space={
        "learning_rate": (1e-5, 1e-2),
        "batch_size": [16, 32, 64],
        "fusion_method": ["concat", "attention", "bilinear"]
    }
)
best_params = optimizer.optimize(train_df, n_trials=50)
```

### Model Deployment
```python
from src.training_utils import ModelDeployment

deployment = ModelDeployment(model_path="models/best_model.pth")
app = deployment.create_api()  # Creates FastAPI application

# Or save for production
deployment.export_onnx("models/model.onnx")
deployment.export_torchscript("models/model.pt")
```

## 📊 Results Analysis

### Performance Metrics
- **RMSE**: Root Mean Square Error for price predictions
- **MAE**: Mean Absolute Error in dollar terms  
- **MAPE**: Mean Absolute Percentage Error
- **R²**: Coefficient of determination
- **Custom**: Price accuracy within 5%, 10%, 15% bands

### Benchmarking
The system includes baseline comparisons:
- Linear regression on tabular features only
- CNN on satellite images only  
- Random Forest ensemble
- Gradient boosting models

## 🛠️ Development

### Testing
```bash
# Run unit tests
python -m pytest tests/ -v

# Test with coverage
python -m pytest tests/ --cov=src --cov-report=html
```

### Code Quality
```bash
# Format code
black src/ notebooks/

# Lint code  
flake8 src/

# Type checking
mypy src/
```

### Adding New Features

1. **New CNN Architecture**: Add to `src/models.py` CNNFeatureExtractor
2. **New Fusion Method**: Extend MultimodalFusionModel class
3. **New API Provider**: Add to `src/data_fetcher.py` SatelliteImageFetcher
4. **New Metrics**: Extend `src/training_utils.py` evaluation functions

## 🐛 Troubleshooting

### Common Issues

**API Key Errors**
```
Error: Invalid API key or quota exceeded
Solution: Verify API keys in .env file and check quota limits
```

**Memory Issues**
```  
Error: CUDA out of memory
Solution: Reduce batch_size in config.yaml or use CPU training
```

**Missing Images**
```
Error: Satellite image not found
Solution: Check internet connection and API key permissions
```

### Debug Mode
Enable detailed logging:
```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📚 References

- [Deep Learning for Real Estate Valuation](https://arxiv.org/abs/xxxx.xxxxx)
- [Multimodal Fusion Techniques](https://arxiv.org/abs/xxxx.xxxxx)
- [Satellite Imagery in Real Estate](https://arxiv.org/abs/xxxx.xxxxx)

## 🔗 Related Projects

- [Property Price Prediction Models](https://github.com/example/property-prediction)
- [Satellite Image Analysis Toolkit](https://github.com/example/sat-analysis)
- [Real Estate Data Pipeline](https://github.com/example/realestate-pipeline)

---

## 📞 Support

For questions or issues:
- Open an issue in the GitHub repository
- Check the troubleshooting section above
- Review the example notebooks for usage patterns

**Built with ❤️ for accurate property valuation using satellite imagery and deep learning**