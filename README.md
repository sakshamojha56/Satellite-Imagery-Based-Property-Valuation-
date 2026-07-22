# Satellite Imagery Based Property Valuation

<p align="center">
<img alt="Python" src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge" />
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge" />
  <img alt="OpenCV" src="https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge" />
  <img alt="Pandas" src="https://img.shields.io/badge/Pandas-150458?style=for-the-badge" />
  <img alt="XGBoost" src="https://img.shields.io/badge/XGBoost-FF6600?style=for-the-badge" />
  <img alt="Computer Vision" src="https://img.shields.io/badge/Computer%20Vision-5C3EE8?style=for-the-badge" />
</p>

<p align="center">
  <strong>A multimodal property valuation pipeline that combines satellite imagery, geospatial features, tabular data, and explainable modeling.</strong>
</p>

This project approaches property valuation as a multimodal machine learning problem. It processes satellite imagery, engineers geospatial and tabular features, trains predictive models, and includes explainability tooling for interpreting valuation drivers.

## Core Capabilities

- Fetches and prepares imagery and property data for modeling.
- Extracts computer-vision and geospatial features.
- Trains tabular and image-aware valuation models.
- Provides explainability workflows for feature contribution analysis.

## Technical Architecture

The codebase separates data fetching, image processing, model definitions, training utilities, and explainability. Notebook workflows sit on top of these modules for preprocessing and model training experiments.

## Architecture Diagram

```mermaid
flowchart TD
  Property["Property and Location Data"] --> Fetcher["Data Fetcher"]
  Imagery["Satellite Imagery"] --> ImagePipeline["Image Processing"]
  Fetcher --> Tabular["Tabular Feature Engineering"]
  ImagePipeline --> VisionFeatures["Visual Feature Extraction"]
  Tabular --> Models["Valuation Models"]
  VisionFeatures --> Models
  Models --> Explain["SHAP and LIME Explainability"]
  Explain --> Valuation["Property Value Insights"]
```

## Technology Stack

- PyTorch and torchvision for image modeling.
- OpenCV, Pillow, scikit-image, and albumentations for image processing.
- GeoPandas, Folium, and Shapely for geospatial workflows.
- XGBoost, LightGBM, SHAP, and LIME for modeling and interpretability.
- Pandas, NumPy, and scikit-learn for tabular ML pipelines.

## Repository Structure

- `data_fetcher.py` - Data acquisition helper.
- `src/image_processing.py` - Imagery processing utilities.
- `src/models.py` - Model definitions.
- `src/training_utils.py` - Training helpers.
- `src/explainability.py` - Model explanation utilities.
- `notebooks` - Preprocessing and model training notebooks.

## Getting Started

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

```bash
jupyter notebook notebooks/model_training.ipynb
```

## Professional Context

This project demonstrates multimodal ML, geospatial data engineering, computer vision, and valuation-focused model interpretability.
