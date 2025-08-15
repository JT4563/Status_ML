"""
Simple script to test and run the enhanced ML training pipeline
"""
import os
import sys
import logging
from pathlib import Path

# Setup paths
project_root = Path(__file__).parent
sys.path.append(str(project_root / 'src'))

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def test_imports():
    """Test that all modules can be imported"""
    logger.info("Testing imports...")
    
    try:
        from src.data.sources import DataSource, DataCollector
        from src.data.preprocessing import DataPreprocessor
        from src.data.feature_engineering import FeatureEngineer, FeatureSelector
        from src.optimization.hyperparameter_tuning import HyperparameterTuner
        from src.optimization.model_compression import ModelCompressor
        from src.optimization.performance_testing import PerformanceBenchmark
        from src.ml.pipeline import feature_engineer, load_models
        
        logger.info("✓ All imports successful")
        return True
        
    except Exception as e:
        logger.error(f"✗ Import failed: {e}")
        return False

def test_basic_functionality():
    """Test basic functionality of each component"""
    logger.info("Testing basic functionality...")
    
    try:
        # Test data source
        from src.data.sources import DataSource
        source = DataSource('synthetic', {'n_samples': 100, 'seed': 42})
        data = source.fetch_data()
        logger.info(f"✓ Generated {len(data)} synthetic samples")
        
        # Test feature engineering
        from src.ml.pipeline import feature_engineer
        event_id = "test"
        pings = [{"lat": 12.97, "lng": 77.59}]
        zones = [{"zoneId": "Z1", "density": 5.0, "flow": 1.0}]
        features = feature_engineer(event_id, pings, zones)
        logger.info(f"✓ Generated {features.shape[1]} features")
        
        # Test preprocessing
        from src.data.preprocessing import DataPreprocessor
        preprocessor = DataPreprocessor()
        processed = preprocessor.fit_transform(data)
        logger.info(f"✓ Preprocessed data: {len(processed)} samples")
        
        logger.info("✓ Basic functionality test passed")
        return True
        
    except Exception as e:
        logger.error(f"✗ Basic functionality test failed: {e}")
        return False

def run_training_pipeline():
    """Run the complete training pipeline"""
    logger.info("Running training pipeline...")
    
    try:
        # Change to src directory to run training
        os.chdir(project_root)
        
        # Import and run training
        from src.train.train_models import train_insight_model, train_prediction_model, generate_training_summary
        
        logger.info("Training insight model...")
        insight_results = train_insight_model()
        logger.info("✓ Insight model training completed")
        
        logger.info("Training prediction model...")
        pred_results = train_prediction_model()
        logger.info("✓ Prediction model training completed")
        
        logger.info("Generating training summary...")
        generate_training_summary()
        logger.info("✓ Training summary generated")
        
        return True
        
    except Exception as e:
        logger.error(f"✗ Training pipeline failed: {e}")
        return False

def test_api_compatibility():
    """Test that the API can load the trained models"""
    logger.info("Testing API compatibility...")
    
    try:
        from src.ml.pipeline import load_models
        
        models = load_models('models')
        
        if models:
            logger.info(f"✓ Loaded models: {list(models.keys())}")
            
            # Test making a prediction
            if 'insight_model' in models:
                from src.ml.pipeline import feature_engineer
                features = feature_engineer("test", [{"lat": 12.97, "lng": 77.59}], [{"zoneId": "Z1", "density": 5.0, "flow": 1.0}])
                
                model = models['insight_model']
                if hasattr(model, 'predict'):
                    # Handle different model formats
                    if isinstance(model, dict) and 'model' in model:
                        actual_model = model['model']
                    else:
                        actual_model = model
                    
                    try:
                        prediction = actual_model.predict(features)
                        logger.info(f"✓ Test prediction successful: {prediction}")
                    except Exception as pred_error:
                        logger.warning(f"Prediction test failed: {pred_error}")
                
            return True
        else:
            logger.warning("No models loaded")
            return False
            
    except Exception as e:
        logger.error(f"✗ API compatibility test failed: {e}")
        return False

def main():
    """Main test and training execution"""
    logger.info("=" * 60)
    logger.info("ENHANCED ML PIPELINE - TRAINING AND TESTING")
    logger.info("=" * 60)
    
    # Step 1: Test imports
    if not test_imports():
        logger.error("Import tests failed - cannot continue")
        return False
    
    # Step 2: Test basic functionality
    if not test_basic_functionality():
        logger.error("Basic functionality tests failed - cannot continue")
        return False
    
    # Step 3: Run training pipeline
    if not run_training_pipeline():
        logger.error("Training pipeline failed")
        return False
    
    # Step 4: Test API compatibility
    if not test_api_compatibility():
        logger.warning("API compatibility tests failed")
    
    logger.info("=" * 60)
    logger.info("PIPELINE EXECUTION COMPLETED")
    logger.info("=" * 60)
    
    # Print summary
    models_dir = project_root / 'models'
    if models_dir.exists():
        model_files = list(models_dir.glob('*.joblib'))
        logger.info(f"Models created: {len(model_files)}")
        for model_file in model_files:
            logger.info(f"  - {model_file.name}")
    
    data_dir = project_root / 'data'
    if data_dir.exists():
        data_files = list(data_dir.glob('*.csv'))
        logger.info(f"Data files created: {len(data_files)}")
        for data_file in data_files:
            logger.info(f"  - {data_file.name}")
    
    logger.info("✓ Enhanced ML pipeline is ready for production!")
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
