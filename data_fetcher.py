#!/usr/bin/env python3
"""
Satellite Image Data Fetcher

This script downloads satellite images for property locations using various APIs.
Supports Google Maps Static API, Mapbox Static API, and Sentinel Hub.
"""

import os
import time
import requests
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, Dict, List
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from PIL import Image
import hashlib
import json
from dataclasses import dataclass

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

@dataclass
class ImageConfig:
    """Configuration for satellite image fetching"""
    width: int = 640
    height: int = 640
    zoom: int = 18
    maptype: str = 'satellite'
    format: str = 'jpg'
    
class SatelliteImageFetcher:
    """
    Fetches satellite images using multiple APIs with fallback mechanisms
    """
    
    def __init__(self, config: ImageConfig = None):
        self.config = config or ImageConfig()
        self.session = requests.Session()
        self.session.headers.update({'User-Agent': 'Property-Valuation-Research/1.0'})
        
        # Load API keys from environment
        self.google_api_key = os.getenv('GOOGLE_MAPS_API_KEY')
        self.mapbox_token = os.getenv('MAPBOX_ACCESS_TOKEN')
        
        # Cache for already downloaded images
        self.cache_dir = Path('data/images/cache')
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
    def _generate_image_hash(self, lat: float, lng: float, config: ImageConfig) -> str:
        """Generate unique hash for image based on coordinates and config"""
        hash_string = f"{lat}_{lng}_{config.width}_{config.height}_{config.zoom}_{config.maptype}"
        return hashlib.md5(hash_string.encode()).hexdigest()
    
    def fetch_google_satellite_image(self, lat: float, lng: float, 
                                   output_path: str) -> bool:
        """
        Fetch satellite image using Google Maps Static API
        
        Args:
            lat: Latitude
            lng: Longitude  
            output_path: Path to save the image
            
        Returns:
            bool: Success status
        """
        if not self.google_api_key:
            logger.warning("Google Maps API key not found")
            return False
            
        try:
            url = "https://maps.googleapis.com/maps/api/staticmap"
            params = {
                'center': f"{lat},{lng}",
                'zoom': self.config.zoom,
                'size': f"{self.config.width}x{self.config.height}",
                'maptype': self.config.maptype,
                'format': self.config.format,
                'key': self.google_api_key
            }
            
            response = self.session.get(url, params=params, timeout=30)
            response.raise_for_status()
            
            # Check if response is valid image
            if response.headers.get('content-type', '').startswith('image'):
                with open(output_path, 'wb') as f:
                    f.write(response.content)
                logger.info(f"Downloaded Google image: {output_path}")
                return True
            else:
                logger.error(f"Invalid response from Google API for {lat}, {lng}")
                return False
                
        except requests.exceptions.RequestException as e:
            logger.error(f"Google API error for {lat}, {lng}: {e}")
            return False
    
    def fetch_mapbox_satellite_image(self, lat: float, lng: float, 
                                   output_path: str) -> bool:
        """
        Fetch satellite image using Mapbox Static API
        
        Args:
            lat: Latitude
            lng: Longitude
            output_path: Path to save the image
            
        Returns:
            bool: Success status
        """
        if not self.mapbox_token:
            logger.warning("Mapbox access token not found")
            return False
            
        try:
            # Mapbox Static Images API v2
            url = f"https://api.mapbox.com/styles/v1/mapbox/satellite-v9/static/{lng},{lat},{self.config.zoom}/{self.config.width}x{self.config.height}"
            
            params = {
                'access_token': self.mapbox_token,
                '@2x': 'true' if self.config.width > 512 else 'false'
            }
            
            response = self.session.get(url, params=params, timeout=30)
            response.raise_for_status()
            
            with open(output_path, 'wb') as f:
                f.write(response.content)
            logger.info(f"Downloaded Mapbox image: {output_path}")
            return True
            
        except requests.exceptions.RequestException as e:
            logger.error(f"Mapbox API error for {lat}, {lng}: {e}")
            return False
    
    def fetch_open_satellite_image(self, lat: float, lng: float, 
                                 output_path: str) -> bool:
        """
        Fetch satellite image using free OpenStreetMap satellite tiles
        
        Args:
            lat: Latitude
            lng: Longitude
            output_path: Path to save the image
            
        Returns:
            bool: Success status
        """
        try:
            # Using Esri World Imagery (free tier)
            url = f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/export"
            
            # Calculate bounding box for the location
            bbox_size = 0.005  # Approximately 500m x 500m
            bbox = f"{lng-bbox_size},{lat-bbox_size},{lng+bbox_size},{lat+bbox_size}"
            
            params = {
                'bbox': bbox,
                'bboxSR': '4326',
                'size': f"{self.config.width},{self.config.height}",
                'imageSR': '4326',
                'format': 'jpg',
                'f': 'image'
            }
            
            response = self.session.get(url, params=params, timeout=30)
            response.raise_for_status()
            
            with open(output_path, 'wb') as f:
                f.write(response.content)
            logger.info(f"Downloaded Esri image: {output_path}")
            return True
            
        except requests.exceptions.RequestException as e:
            logger.error(f"Esri API error for {lat}, {lng}: {e}")
            return False
    
    def fetch_image_with_fallback(self, lat: float, lng: float, 
                                property_id: str, output_dir: str) -> Optional[str]:
        """
        Fetch satellite image with multiple API fallbacks
        
        Args:
            lat: Latitude
            lng: Longitude
            property_id: Unique identifier for the property
            output_dir: Directory to save images
            
        Returns:
            str: Path to downloaded image or None if all methods failed
        """
        # Check cache first
        image_hash = self._generate_image_hash(lat, lng, self.config)
        cache_path = self.cache_dir / f"{image_hash}.{self.config.format}"
        
        if cache_path.exists():
            # Copy from cache to output directory
            output_path = Path(output_dir) / f"{property_id}.{self.config.format}"
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(cache_path, 'rb') as src, open(output_path, 'wb') as dst:
                dst.write(src.read())
            logger.info(f"Used cached image for property {property_id}")
            return str(output_path)
        
        # Try different APIs in order of preference
        output_path = Path(output_dir) / f"{property_id}.{self.config.format}"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        apis = [
            ('Google Maps', self.fetch_google_satellite_image),
            ('Mapbox', self.fetch_mapbox_satellite_image),
            ('Esri World Imagery', self.fetch_open_satellite_image)
        ]
        
        for api_name, api_func in apis:
            try:
                if api_func(lat, lng, str(output_path)):
                    # Validate image
                    if self._validate_image(output_path):
                        # Cache the image
                        with open(output_path, 'rb') as src, open(cache_path, 'wb') as dst:
                            dst.write(src.read())
                        logger.info(f"Successfully fetched image using {api_name}")
                        return str(output_path)
                    else:
                        logger.warning(f"Invalid image from {api_name}")
                        
            except Exception as e:
                logger.error(f"Error with {api_name}: {e}")
                continue
                
            # Rate limiting
            time.sleep(0.1)
        
        logger.error(f"Failed to fetch image for property {property_id} at ({lat}, {lng})")
        return None
    
    def _validate_image(self, image_path: Path) -> bool:
        """Validate that the downloaded file is a proper image"""
        try:
            with Image.open(image_path) as img:
                img.verify()
            return True
        except Exception as e:
            logger.warning(f"Invalid image {image_path}: {e}")
            return False
    
    def fetch_batch_images(self, properties_df: pd.DataFrame, 
                          output_dir: str = 'data/images',
                          max_workers: int = 5) -> pd.DataFrame:
        """
        Fetch satellite images for multiple properties in parallel
        
        Args:
            properties_df: DataFrame with columns ['id', 'lat', 'long']
            output_dir: Directory to save images
            max_workers: Number of parallel workers
            
        Returns:
            DataFrame with added 'image_path' column
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        results = []
        
        def fetch_single_image(row):
            """Fetch image for single property"""
            property_id = row['id'] if 'id' in row else row.name
            lat, lng = row['lat'], row['long']
            
            image_path = self.fetch_image_with_fallback(
                lat, lng, str(property_id), str(output_dir)
            )
            
            return {
                'property_id': property_id,
                'image_path': image_path,
                'lat': lat,
                'lng': lng
            }
        
        # Process images in parallel
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(fetch_single_image, row) 
                      for _, row in properties_df.iterrows()]
            
            for i, future in enumerate(as_completed(futures)):
                result = future.result()
                results.append(result)
                
                if (i + 1) % 10 == 0:
                    logger.info(f"Processed {i + 1}/{len(futures)} images")
        
        # Create results DataFrame
        results_df = pd.DataFrame(results)
        
        # Merge with original DataFrame
        if 'id' in properties_df.columns:
            merged_df = properties_df.merge(
                results_df, left_on='id', right_on='property_id', how='left'
            )
        else:
            results_df['property_id'] = results_df['property_id'].astype(int)
            merged_df = properties_df.merge(
                results_df, left_index=True, right_on='property_id', how='left'
            )
        
        # Log statistics
        successful_downloads = merged_df['image_path'].notna().sum()
        total_properties = len(merged_df)
        success_rate = successful_downloads / total_properties * 100
        
        logger.info(f"Successfully downloaded {successful_downloads}/{total_properties} "
                   f"images ({success_rate:.1f}% success rate)")
        
        return merged_df

def load_property_data(file_path: str) -> pd.DataFrame:
    """Load property data from Excel or CSV file"""
    file_path = Path(file_path)
    
    if file_path.suffix.lower() in ['.xlsx', '.xls']:
        df = pd.read_excel(file_path)
    elif file_path.suffix.lower() == '.csv':
        df = pd.read_csv(file_path)
    else:
        raise ValueError(f"Unsupported file format: {file_path.suffix}")
    
    # Standardize column names
    column_mapping = {
        'latitude': 'lat',
        'longitude': 'long',
        'lng': 'long'
    }
    
    df = df.rename(columns=column_mapping)
    
    # Validate required columns
    required_columns = ['lat', 'long']
    missing_columns = [col for col in required_columns if col not in df.columns]
    
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")
    
    # Clean coordinates
    df = df.dropna(subset=['lat', 'long'])
    df = df[(df['lat'].between(-90, 90)) & (df['long'].between(-180, 180))]
    
    logger.info(f"Loaded {len(df)} properties from {file_path}")
    return df

def main():
    """Main function for command line usage"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Fetch satellite images for properties')
    parser.add_argument('input_file', help='Path to Excel/CSV file with property data')
    parser.add_argument('--output-dir', default='data/images', 
                       help='Output directory for images')
    parser.add_argument('--max-workers', type=int, default=5,
                       help='Number of parallel workers')
    parser.add_argument('--zoom', type=int, default=18,
                       help='Zoom level for satellite images')
    parser.add_argument('--size', nargs=2, type=int, default=[640, 640],
                       help='Image dimensions (width height)')
    
    args = parser.parse_args()
    
    # Load property data
    try:
        properties_df = load_property_data(args.input_file)
    except Exception as e:
        logger.error(f"Error loading data: {e}")
        return
    
    # Configure image fetcher
    config = ImageConfig(
        width=args.size[0],
        height=args.size[1],
        zoom=args.zoom
    )
    
    fetcher = SatelliteImageFetcher(config)
    
    # Fetch images
    results_df = fetcher.fetch_batch_images(
        properties_df, 
        args.output_dir, 
        max_workers=args.max_workers
    )
    
    # Save results
    output_file = Path(args.output_dir).parent / 'properties_with_images.csv'
    results_df.to_csv(output_file, index=False)
    logger.info(f"Results saved to {output_file}")

if __name__ == '__main__':
    main()