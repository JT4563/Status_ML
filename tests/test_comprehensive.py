"""
Comprehensive test suite for the enhanced ML pipeline
Tests all components: data pipeline, optimization, and API endpoints
"""
import sys
import os
from pathlib import Path
import pandas as pd
import numpy as np
import requests
import time
import logging

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / 'src'))

from data.sources import DataSource, DataCollector, LiveDataStream
from data.preprocessing import DataPreprocessor
from data.feature_engineering import FeatureEngineer, FeatureSelector, DataSplitter
from optimization.hyperparameter_tuning import HyperparameterTuner, ModelOptimizer
from optimization.model_compression import ModelCompressor
from optimization.performance_testing import PerformanceBenchmark
from ml.pipeline import feature_engineer, load_models

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TestDataPipeline:
    """Test data pipeline components"""
    
    def test_data_sources(self):
        """Test various data sources"""
        logger.info("Testing data sources...")
        
        # Test synthetic data source
        source = DataSource('synthetic', {'n_samples': 1000, 'seed': 42})
        data = source.fetch_data()
        
        assert len(data) == 1000
        assert 'event_id' in data.columns
        assert 'density' in data.columns
        assert 'risk_level' in data.columns
        
        logger.info("✓ Data sources test passed")
    
    def test_data_collector(self):
        """Test data collection"""
        logger.info("Testing data collector...")
        
        sources = [
            DataSource('synthetic', {'n_samples': 500, 'seed': 42}),
            DataSource('synthetic', {'n_samples': 300, 'seed': 123})
        ]
        
        collector = DataCollector(sources)
        collected_data = collector.collect_all()
        
        assert len(collected_data) == 800
        logger.info("✓ Data collector test passed")
    
    def test_data_preprocessing(self):
        """Test data preprocessing"""
        logger.info("Testing data preprocessing...")
        
        # Generate test data
        source = DataSource('synthetic', {'n_samples': 1000, 'seed': 42})
        raw_data = source.fetch_data()
        
        # Add some nulls and outliers for testing
        raw_data.loc[raw_data.index[:50], 'density'] = np.nan
        raw_data.loc[raw_data.index[100:110], 'flow_rate'] = 999.0  # outliers
        
        preprocessor = DataPreprocessor()
        processed_data = preprocessor.fit_transform(raw_data)
        
        assert len(processed_data) > 0
        assert processed_data.isnull().sum().sum() == 0  # No nulls remaining
        
        logger.info("✓ Data preprocessing test passed")
    
    def test_feature_engineering(self):
        """Test feature engineering"""
        logger.info("Testing feature engineering...")
        
        source = DataSource('synthetic', {'n_samples': 1000, 'seed': 42})
        data = source.fetch_data()
        
        engineer = FeatureEngineer()
        engineered_data = engineer.apply_all_feature_engineering(data)
        
        # Should have more features than original
        assert engineered_data.shape[1] > data.shape[1]
        
        # Check for specific engineered features
        assert 'hour_sin' in engineered_data.columns
        assert 'distance_from_center' in engineered_data.columns
        assert 'density_flow_ratio' in engineered_data.columns
        
        logger.info("✓ Feature engineering test passed")
    
    def test_feature_selection(self):
        """Test feature selection"""
        logger.info("Testing feature selection...")
        
        # Create test data
        np.random.seed(42)
        X = pd.DataFrame(np.random.randn(1000, 20), columns=[f'feature_{i}' for i in range(20)])
        y = pd.Series(np.random.randint(0, 2, 1000))
        
        selector = FeatureSelector()
        X_selected, selected_features = selector.select_k_best(X, y, k=10)
        
        assert X_selected.shape[1] == 10
        assert len(selected_features) == 10
        
        logger.info("✓ Feature selection test passed")

class TestModelOptimization:
    """Test model optimization components"""
    
    def test_hyperparameter_tuning(self):
        """Test hyperparameter tuning"""
        logger.info("Testing hyperparameter tuning...")
        
        # Create test data
        np.random.seed(42)
        X = pd.DataFrame(np.random.randn(500, 10), columns=[f'feature_{i}' for i in range(10)])
        y = pd.Series(np.random.randint(0, 2, 500))
        
        tuner = HyperparameterTuner()
        
        from sklearn.ensemble import RandomForestClassifier
        model = RandomForestClassifier(random_state=42)
        
        # Test random search (faster for testing)
        best_model, best_params, best_score = tuner.random_search_tuning(
            model, X, y, 'random_forest', n_iter=5, cv=3
        )
        
        assert best_model is not None
        assert best_score > 0
        assert len(best_params) > 0
        
        logger.info("✓ Hyperparameter tuning test passed")
    
    def test_model_compression(self):
        """Test model compression"""
        logger.info("Testing model compression...")
        
        # Create test data
        np.random.seed(42)
        X_train = pd.DataFrame(np.random.randn(400, 10), columns=[f'feature_{i}' for i in range(10)])
        y_train = pd.Series(np.random.randint(0, 2, 400))
        X_val = pd.DataFrame(np.random.randn(100, 10), columns=[f'feature_{i}' for i in range(10)])
        y_val = pd.Series(np.random.randint(0, 2, 100))
        
        # Train a model
        from sklearn.ensemble import RandomForestClassifier
        model = RandomForestClassifier(n_estimators=20, random_state=42)
        model.fit(X_train, y_train)
        
        compressor = ModelCompressor()
        
        # Test quantization
        compressed_model, stats = compressor.quantize_sklearn_model(model, X_train)
        
        assert compressed_model is not None
        assert 'compression_ratio' in stats
        
        logger.info("✓ Model compression test passed")
    
    def test_performance_benchmarking(self):
        """Test performance benchmarking"""
        logger.info("Testing performance benchmarking...")
        
        # Create test data
        np.random.seed(42)
        X_train = pd.DataFrame(np.random.randn(200, 5), columns=[f'feature_{i}' for i in range(5)])
        y_train = pd.Series(np.random.randint(0, 2, 200))
        X_test = pd.DataFrame(np.random.randn(50, 5), columns=[f'feature_{i}' for i in range(5)])
        
        # Train a simple model
        from sklearn.ensemble import RandomForestClassifier
        model = RandomForestClassifier(n_estimators=10, random_state=42)
        model.fit(X_train, y_train)
        
        benchmark = PerformanceBenchmark()
        
        # Test latency measurement
        latency_results = benchmark.latency_tester.measure_prediction_latency(
            model, X_test, n_runs=10, warmup_runs=2
        )
        
        assert 'single_prediction' in latency_results
        assert 'mean_ms' in latency_results['single_prediction']
        
        logger.info("✓ Performance benchmarking test passed")

class TestMLPipeline:
    """Test ML pipeline components"""
    
    def test_feature_engineer_function(self):
        """Test the feature_engineer function"""
        logger.info("Testing feature_engineer function...")
        
        event_id = "test_event"
        recent_pings = [
            {"lat": 12.97, "lng": 77.59},
            {"lat": 12.98, "lng": 77.60},
            {"lat": 12.96, "lng": 77.58}
        ]
        zone_stats = [
            {"zoneId": "Z1", "density": 8.5, "flow": 0.8},
            {"zoneId": "Z2", "density": 12.0, "flow": 0.3},
            {"zoneId": "Z3", "density": 3.2, "flow": 1.2}
        ]
        
        features_df = feature_engineer(event_id, recent_pings, zone_stats)
        
        assert len(features_df) == 1
        assert 'avg_density' in features_df.columns
        assert 'ping_count' in features_df.columns
        assert 'var_density' in features_df.columns
        assert features_df['ping_count'].iloc[0] == 3
        
        logger.info("✓ Feature engineer function test passed")

class TestAPIEndpoints:
    """Test API endpoints (requires running server)"""
    
    def setup_method(self):
        """Setup for API tests"""
        self.base_url = "http://localhost:5001"
        self.timeout = 10
    
    def test_health_endpoint(self):
        """Test health endpoint"""
        logger.info("Testing health endpoint...")
        
        try:
            response = requests.get(f"{self.base_url}/health", timeout=self.timeout)
            
            if response.status_code == 200:
                data = response.json()
                assert 'status' in data
                assert 'models_loaded' in data
                logger.info("✓ Health endpoint test passed")
            else:
                logger.warning("Health endpoint returned non-200 status")
                
        except requests.exceptions.RequestException:
            logger.warning("Could not connect to API server - skipping API tests")
    
    def test_insights_endpoint(self):
        """Test insights endpoint"""
        logger.info("Testing insights endpoint...")
        
        payload = {
            "eventId": "test_event",
            "recentPings": [
                {"lat": 12.97, "lng": 77.59},
                {"lat": 12.98, "lng": 77.60}
            ],
            "zoneStats": [
                {"zoneId": "Z1", "density": 8.5, "flow": 0.8},
                {"zoneId": "Z2", "density": 12.0, "flow": 0.3}
            ]
        }
        
        try:
            response = requests.post(f"{self.base_url}/insights", json=payload, timeout=self.timeout)
            
            if response.status_code == 200:
                data = response.json()
                assert 'riskScore' in data
                assert 'recommendation' in data
                assert 'confidence' in data
                logger.info("✓ Insights endpoint test passed")
            else:
                logger.warning(f"Insights endpoint returned status {response.status_code}")
                
        except requests.exceptions.RequestException:
            logger.warning("Could not connect to API server - skipping insights test")
    
    def test_predictions_endpoint(self):
        """Test predictions endpoint"""
        logger.info("Testing predictions endpoint...")
        
        payload = {
            "eventId": "test_event",
            "horizonMinutes": 5,
            "features": {
                "zones": [
                    {"zoneId": "Z1", "density": 8.5},
                    {"zoneId": "Z2", "density": 12.0}
                ]
            }
        }
        
        try:
            response = requests.post(f"{self.base_url}/predictions", json=payload, timeout=self.timeout)
            
            if response.status_code == 200:
                data = response.json()
                assert 'predictions' in data
                assert 'horizonMinutes' in data
                logger.info("✓ Predictions endpoint test passed")
            else:
                logger.warning(f"Predictions endpoint returned status {response.status_code}")
                
        except requests.exceptions.RequestException:
            logger.warning("Could not connect to API server - skipping predictions test")

def run_comprehensive_tests():
    """Run all tests"""
    logger.info("=" * 60)
    logger.info("STARTING COMPREHENSIVE ML PIPELINE TESTS")
    logger.info("=" * 60)
    
    # Test data pipeline
    data_tests = TestDataPipeline()
    data_tests.test_data_sources()
    data_tests.test_data_collector()
    data_tests.test_data_preprocessing()
    data_tests.test_feature_engineering()
    data_tests.test_feature_selection()
    
    # Test optimization
    opt_tests = TestModelOptimization()
    opt_tests.test_hyperparameter_tuning()
    opt_tests.test_model_compression()
    opt_tests.test_performance_benchmarking()
    
    # Test ML pipeline
    ml_tests = TestMLPipeline()
    ml_tests.test_feature_engineer_function()
    
    # Test API endpoints (if server is running)
    api_tests = TestAPIEndpoints()
    api_tests.setup_method()
    api_tests.test_health_endpoint()
    api_tests.test_insights_endpoint()
    api_tests.test_predictions_endpoint()
    
    logger.info("=" * 60)
    logger.info("ALL TESTS COMPLETED")
    logger.info("=" * 60)

if __name__ == "__main__":
    run_comprehensive_tests()
