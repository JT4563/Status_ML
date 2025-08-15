import os
import joblib
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)

def feature_engineer(eventId: str, recentPings: List[Dict], zoneStats: List[Dict]) -> pd.DataFrame:
    """Enhanced feature engineering with comprehensive feature set"""
    
    # Basic density features
    densities = [z.get('density', 0.0) for z in zoneStats]
    flows = [z.get('flow', 0.0) for z in zoneStats]
    
    avg_density = float(sum(densities) / len(densities)) if densities else 0.0
    max_density = float(max(densities)) if densities else 0.0
    min_density = float(min(densities)) if densities else 0.0
    var_density = float(np.var(densities)) if densities else 0.0
    std_density = float(np.std(densities)) if densities else 0.0
    
    avg_flow = float(sum(flows) / len(flows)) if flows else 0.0
    max_flow = float(max(flows)) if flows else 0.0
    min_flow = float(min(flows)) if flows else 0.0
    
    # Ping-based features
    ping_count = len(recentPings or [])
    
    if recentPings:
        lats = [p.get('lat', 0.0) for p in recentPings]
        lngs = [p.get('lng', 0.0) for p in recentPings]
        
        lat_spread = float(max(lats) - min(lats)) if len(lats) > 1 else 0.0
        lng_spread = float(max(lngs) - min(lngs)) if len(lngs) > 1 else 0.0
        
        # Calculate center and dispersion
        center_lat = float(sum(lats) / len(lats))
        center_lng = float(sum(lngs) / len(lngs))
        
        # Distance from center for each ping
        distances = [
            np.sqrt((lat - center_lat)**2 + (lng - center_lng)**2)
            for lat, lng in zip(lats, lngs)
        ]
        avg_distance_from_center = float(sum(distances) / len(distances)) if distances else 0.0
        max_distance_from_center = float(max(distances)) if distances else 0.0
    else:
        lat_spread = lng_spread = 0.0
        avg_distance_from_center = max_distance_from_center = 0.0
    
    # Risk indicators
    high_density_zones = sum(1 for d in densities if d > 8.0)
    low_flow_zones = sum(1 for f in flows if f < 0.3)
    
    # Interaction features
    density_flow_ratio = avg_density / (avg_flow + 1e-8)
    density_ping_ratio = avg_density / (ping_count + 1)
    
    # Zone-level aggregations
    zone_count = len(zoneStats)
    zones_above_threshold = sum(1 for z in zoneStats if z.get('density', 0) > 5.0)
    zone_risk_ratio = zones_above_threshold / zone_count if zone_count > 0 else 0.0
    
    # Temporal features (mock for now, could be enhanced with actual timestamps)
    current_hour = 14  # Mock hour
    is_peak_hour = 1 if current_hour in [7, 8, 9, 17, 18, 19] else 0
    is_weekend = 0  # Mock
    
    # Create feature vector
    features = {
        'avg_density': avg_density,
        'max_density': max_density,
        'min_density': min_density,
        'var_density': var_density,
        'std_density': std_density,
        'avg_flow': avg_flow,
        'max_flow': max_flow,
        'min_flow': min_flow,
        'ping_count': ping_count,
        'lat_spread': lat_spread,
        'lng_spread': lng_spread,
        'avg_distance_from_center': avg_distance_from_center,
        'max_distance_from_center': max_distance_from_center,
        'high_density_zones': high_density_zones,
        'low_flow_zones': low_flow_zones,
        'density_flow_ratio': density_flow_ratio,
        'density_ping_ratio': density_ping_ratio,
        'zone_count': zone_count,
        'zones_above_threshold': zones_above_threshold,
        'zone_risk_ratio': zone_risk_ratio,
        'current_hour': current_hour,
        'is_peak_hour': is_peak_hour,
        'is_weekend': is_weekend
    }
    
    return pd.DataFrame([features])

def load_models(model_dir='models') -> Dict[str, Any]:
    """Load trained models with enhanced error handling"""
    models = {}
    
    # Model paths
    insight_path = os.path.join(model_dir, 'insight_model.joblib')
    pred_path = os.path.join(model_dir, 'pred_model.joblib')
    
    try:
        if os.path.exists(insight_path):
            insight_data = joblib.load(insight_path)
            
            # Handle both old format (direct model) and new format (dict with model)
            if isinstance(insight_data, dict):
                models['insight_model'] = insight_data.get('model', insight_data)
                models['insight_features'] = insight_data.get('selected_features', [])
                models['insight_metadata'] = {
                    'test_accuracy': insight_data.get('test_accuracy', 0.0),
                    'performance_score': insight_data.get('performance_results', {}).get('performance_score', 0.0)
                }
            else:
                models['insight_model'] = insight_data
                models['insight_features'] = []
                models['insight_metadata'] = {}
            
            logger.info(f"Loaded insight model from {insight_path}")
            
        if os.path.exists(pred_path):
            pred_data = joblib.load(pred_path)
            
            # Handle both old format (direct model) and new format (dict with model)
            if isinstance(pred_data, dict):
                models['pred_model'] = pred_data.get('model', pred_data)
                models['pred_features'] = pred_data.get('feature_columns', [])
                models['pred_metadata'] = {
                    'test_accuracy': pred_data.get('test_accuracy', 0.0),
                    'performance_score': pred_data.get('performance_results', {}).get('performance_score', 0.0)
                }
            else:
                models['pred_model'] = pred_data
                models['pred_features'] = []
                models['pred_metadata'] = {}
            
            logger.info(f"Loaded prediction model from {pred_path}")
            
    except Exception as e:
        logger.error(f"Error loading models: {e}")
        # Fallback to empty models dict
        models = {}
    
    # Load preprocessing pipeline if available
    pipeline_path = os.path.join(model_dir, 'preprocessing_pipeline.joblib')
    if os.path.exists(pipeline_path):
        try:
            models['preprocessing_pipeline'] = joblib.load(pipeline_path)
            logger.info("Loaded preprocessing pipeline")
        except Exception as e:
            logger.warning(f"Could not load preprocessing pipeline: {e}")
    
    # Load feature selection artifacts if available
    feature_selection_path = os.path.join(model_dir, 'feature_selection.joblib')
    if os.path.exists(feature_selection_path):
        try:
            feature_selection_data = joblib.load(feature_selection_path)
            models['feature_selector'] = feature_selection_data.get('selector')
            models['selected_features'] = feature_selection_data.get('selected_features', [])
            logger.info("Loaded feature selection artifacts")
        except Exception as e:
            logger.warning(f"Could not load feature selection artifacts: {e}")
    
    logger.info(f"Loaded {len([k for k in models.keys() if 'model' in k])} models")
    
    return models

def prepare_prediction_features(features_df: pd.DataFrame, selected_features: List[str] = None) -> pd.DataFrame:
    """Prepare features for prediction by selecting relevant columns"""
    
    if selected_features:
        # Use only selected features
        available_features = [f for f in selected_features if f in features_df.columns]
        if available_features:
            return features_df[available_features]
        else:
            logger.warning("No selected features found in feature DataFrame, using all available")
    
    # Use all numeric features
    numeric_features = features_df.select_dtypes(include=[np.number])
    return numeric_features

def get_model_metadata(models: Dict[str, Any]) -> Dict[str, Any]:
    """Get metadata about loaded models"""
    metadata = {
        'models_loaded': list([k for k in models.keys() if 'model' in k]),
        'total_models': len([k for k in models.keys() if 'model' in k]),
        'has_preprocessing': 'preprocessing_pipeline' in models,
        'has_feature_selection': 'feature_selector' in models
    }
    
    # Add individual model metadata
    if 'insight_metadata' in models:
        metadata['insight_model'] = models['insight_metadata']
    
    if 'pred_metadata' in models:
        metadata['pred_model'] = models['pred_metadata']
    
    return metadata

def validate_model_input(features_df: pd.DataFrame, model_type: str = 'insight') -> bool:
    """Validate input features for model prediction"""
    
    if features_df.empty:
        logger.error("Empty feature DataFrame provided")
        return False
    
    # Check for required columns based on model type
    if model_type == 'insight':
        required_cols = ['avg_density', 'ping_count']
    else:  # prediction model
        required_cols = ['density', 'horizon']
    
    missing_cols = [col for col in required_cols if col not in features_df.columns]
    if missing_cols:
        logger.error(f"Missing required columns for {model_type} model: {missing_cols}")
        return False
    
    # Check for NaN values
    if features_df.isnull().any().any():
        logger.warning("NaN values detected in features, filling with zeros")
        features_df.fillna(0, inplace=True)
    
    return True
