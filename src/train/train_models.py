"""
Comprehensive ML Training Pipeline with Data Processing and Optimization

Features:
- Data ingestion from multiple sources
- Complete data preprocessing pipeline
- Advanced feature engineering
- Hyperparameter optimization
- Model compression
- Performance benchmarking
"""
import os
import sys
import logging
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from data.sources import DataSource, DataCollector
from data.preprocessing import DataPreprocessor
from data.feature_engineering import FeatureEngineer, FeatureSelector, DimensionalityReducer, DataSplitter
from optimization.hyperparameter_tuning import ModelOptimizer
from optimization.model_compression import ModelCompressor
from optimization.performance_testing import PerformanceBenchmark

import joblib
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

MODEL_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')
DATA_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'data')
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

def setup_data_pipeline():
    """Setup comprehensive data collection and processing pipeline"""
    logger.info("Setting up data pipeline...")
    
    # Configure data sources
    sources = [
        DataSource('synthetic', {
            'n_samples': 15000,
            'seed': 42
        })
    ]
    
    # Collect data
    collector = DataCollector(sources)
    raw_data = collector.collect_all()
    
    if raw_data.empty:
        raise ValueError("No data collected from sources")
    
    logger.info(f"Collected {len(raw_data)} raw samples")
    
    # Save raw data
    raw_data.to_csv(os.path.join(DATA_DIR, 'raw_data.csv'), index=False)
    
    return raw_data

def preprocess_data(raw_data):
    """Complete data preprocessing pipeline"""
    logger.info("Starting data preprocessing...")
    
    preprocessor = DataPreprocessor()
    
    # Apply preprocessing
    processed_data = preprocessor.fit_transform(raw_data)
    
    # Save preprocessing pipeline
    preprocessor.save_pipeline(os.path.join(MODEL_DIR, 'preprocessing_pipeline.joblib'))
    
    logger.info(f"Preprocessing completed. {len(processed_data)} samples remaining")
    
    # Save processed data
    processed_data.to_csv(os.path.join(DATA_DIR, 'processed_data.csv'), index=False)
    
    return processed_data

def engineer_features(processed_data):
    """Advanced feature engineering"""
    logger.info("Starting feature engineering...")
    
    feature_engineer = FeatureEngineer()
    
    # Apply all feature engineering
    engineered_data = feature_engineer.apply_all_feature_engineering(processed_data)
    
    logger.info(f"Feature engineering completed. {engineered_data.shape[1]} features created")
    
    # Save engineered data
    engineered_data.to_csv(os.path.join(DATA_DIR, 'engineered_data.csv'), index=False)
    
    return engineered_data

def select_features(X, y):
    """Feature selection and dimensionality reduction"""
    logger.info("Starting feature selection...")
    
    feature_selector = FeatureSelector()
    
    # Select best features using multiple methods
    X_selected_kbest, features_kbest = feature_selector.select_k_best(X, y, k=30)
    X_selected_mi, features_mi = feature_selector.select_mutual_info(X, y, k=30)
    X_selected_rfe, features_rfe = feature_selector.select_rfe(X, y, n_features=25)
    X_selected_importance, features_importance = feature_selector.select_by_importance(X, y, threshold=0.005)
    
    # Use RFE features as they tend to be most robust
    logger.info(f"Selected {len(features_rfe)} features using RFE")
    
    # Apply PCA for comparison
    reducer = DimensionalityReducer()
    X_pca, pca_transformer = reducer.apply_pca(X_selected_rfe, n_components=0.95)
    
    # Save feature selection artifacts
    joblib.dump({
        'selector': feature_selector,
        'selected_features': features_rfe,
        'pca_transformer': pca_transformer
    }, os.path.join(MODEL_DIR, 'feature_selection.joblib'))
    
    return X_selected_rfe, features_rfe

def optimize_models(X_train, y_train, X_val, y_val):
    """Hyperparameter optimization"""
    logger.info("Starting model optimization...")
    
    optimizer = ModelOptimizer()
    
    # Optimize models
    optimization_results = optimizer.optimize_models(
        X_train, y_train, X_val, y_val, task_type='classification'
    )
    
    best_model = optimization_results['best_model']
    best_model_name = optimization_results['best_model_name']
    
    logger.info(f"Best model: {best_model_name}")
    
    # Save optimization results
    joblib.dump(optimization_results, os.path.join(MODEL_DIR, 'optimization_results.joblib'))
    
    return best_model, optimization_results

def compress_model(model, X_train, y_train, X_val, y_val):
    """Model compression"""
    logger.info("Starting model compression...")
    
    compressor = ModelCompressor()
    
    # Apply compression
    compressed_model, compression_stats = compressor.apply_all_compression(
        model, X_train, y_train, X_val, y_val,
        compression_config={
            'quantize': True,
            'prune': True,
            'distill': False,
            'quantization_bits': 8,
            'pruning_threshold': 0.005
        }
    )
    
    # Save compression results
    joblib.dump({
        'compressed_model': compressed_model,
        'compression_stats': compression_stats
    }, os.path.join(MODEL_DIR, 'compression_results.joblib'))
    
    return compressed_model, compression_stats

def benchmark_performance(model, X_train, y_train, X_test, y_test):
    """Performance benchmarking"""
    logger.info("Starting performance benchmarking...")
    
    benchmark = PerformanceBenchmark()
    
    # Run comprehensive benchmark
    performance_results = benchmark.run_comprehensive_benchmark(
        model, X_train, y_train, X_test,
        benchmark_config={
            'latency_runs': 50,
            'throughput_duration': 15,
            'stress_test_duration': 30,
            'concurrent_workers': 2,
            'memory_predictions': 50
        }
    )
    
    # Generate performance report
    report_path = benchmark.generate_performance_report(
        performance_results, os.path.join(MODEL_DIR, 'performance_report.txt')
    )
    
    # Save performance results
    joblib.dump(performance_results, os.path.join(MODEL_DIR, 'performance_results.joblib'))
    
    return performance_results

def train_insight_model():
    """Train insight model with full pipeline"""
    logger.info("=== Training Insight Model ===")
    
    # 1. Data Pipeline
    raw_data = setup_data_pipeline()
    processed_data = preprocess_data(raw_data)
    engineered_data = engineer_features(processed_data)
    
    # 2. Prepare features and target
    target_col = 'risk_level'
    feature_cols = [col for col in engineered_data.columns if col not in [target_col, 'timestamp']]
    
    X = engineered_data[feature_cols].select_dtypes(include=[np.number])
    y = engineered_data[target_col]
    
    # 3. Feature Selection
    X_selected, selected_features = select_features(X, y)
    
    # 4. Data Splitting
    X_train, X_val, X_test, y_train, y_val, y_test = DataSplitter.train_validation_test_split(
        X_selected, y, train_size=0.7, val_size=0.15, test_size=0.15, stratify=True
    )
    
    # 5. Model Optimization
    best_model, optimization_results = optimize_models(X_train, y_train, X_val, y_val)
    
    # 6. Model Compression
    compressed_model, compression_stats = compress_model(best_model, X_train, y_train, X_val, y_val)
    
    # 7. Performance Benchmarking
    performance_results = benchmark_performance(compressed_model, X_train, y_train, X_test, y_test)
    
    # 8. Final Evaluation
    y_pred = compressed_model.predict(X_test)
    
    logger.info("Final model evaluation:")
    logger.info(f"Test Accuracy: {compressed_model.score(X_test, y_test):.4f}")
    logger.info("\nClassification Report:")
    logger.info(classification_report(y_test, y_pred))
    
    # 9. Save final model
    final_model_data = {
        'model': compressed_model,
        'selected_features': selected_features,
        'optimization_results': optimization_results,
        'compression_stats': compression_stats,
        'performance_results': performance_results,
        'test_accuracy': compressed_model.score(X_test, y_test)
    }
    
    joblib.dump(final_model_data, os.path.join(MODEL_DIR, 'insight_model.joblib'))
    logger.info('Saved optimized insight_model.joblib')
    
    return final_model_data

def train_prediction_model():
    """Train prediction model with full pipeline"""
    logger.info("=== Training Prediction Model ===")
    
    # Load and prepare data for prediction task
    if os.path.exists(os.path.join(DATA_DIR, 'engineered_data.csv')):
        engineered_data = pd.read_csv(os.path.join(DATA_DIR, 'engineered_data.csv'))
    else:
        raw_data = setup_data_pipeline()
        processed_data = preprocess_data(raw_data)
        engineered_data = engineer_features(processed_data)
    
    # Create zone-level features for prediction
    zone_features = []
    for zone_id in engineered_data['zone_id'].unique():
        zone_data = engineered_data[engineered_data['zone_id'] == zone_id]
        
        for horizon in [1, 3, 5, 10]:
            zone_features.append({
                'zone_id': zone_id,
                'density': zone_data['density'].mean(),
                'flow_rate': zone_data['flow_rate'].mean(),
                'occupancy_ratio': zone_data['occupancy_ratio'].mean() if 'occupancy_ratio' in zone_data.columns else 0.5,
                'crowd_speed': zone_data['crowd_speed'].mean() if 'crowd_speed' in zone_data.columns else 2.0,
                'noise_level': zone_data['noise_level'].mean() if 'noise_level' in zone_data.columns else 50.0,
                'horizon': horizon,
                'risk_level': zone_data['risk_level'].max()
            })
    
    pred_data = pd.DataFrame(zone_features)
    
    # Prepare features
    feature_cols = ['density', 'flow_rate', 'occupancy_ratio', 'crowd_speed', 'noise_level', 'horizon']
    X = pred_data[feature_cols]
    y = pred_data['risk_level']
    
    # Split data
    X_train, X_val, X_test, y_train, y_val, y_test = DataSplitter.train_validation_test_split(
        X, y, train_size=0.7, val_size=0.15, test_size=0.15, stratify=True
    )
    
    # Optimize model
    best_model, optimization_results = optimize_models(X_train, y_train, X_val, y_val)
    
    # Compress model
    compressed_model, compression_stats = compress_model(best_model, X_train, y_train, X_val, y_val)
    
    # Benchmark performance
    performance_results = benchmark_performance(compressed_model, X_train, y_train, X_test, y_test)
    
    # Final evaluation
    test_accuracy = compressed_model.score(X_test, y_test)
    logger.info(f"Prediction model test accuracy: {test_accuracy:.4f}")
    
    # Save final model
    final_model_data = {
        'model': compressed_model,
        'feature_columns': feature_cols,
        'optimization_results': optimization_results,
        'compression_stats': compression_stats,
        'performance_results': performance_results,
        'test_accuracy': test_accuracy
    }
    
    joblib.dump(final_model_data, os.path.join(MODEL_DIR, 'pred_model.joblib'))
    logger.info('Saved optimized pred_model.joblib')
    
    return final_model_data

def generate_training_summary():
    """Generate comprehensive training summary"""
    logger.info("Generating training summary...")
    
    summary_path = os.path.join(MODEL_DIR, 'training_summary.txt')
    
    with open(summary_path, 'w') as f:
        f.write("=== ML TRAINING PIPELINE SUMMARY ===\n\n")
        
        # Load results if available
        try:
            insight_results = joblib.load(os.path.join(MODEL_DIR, 'insight_model.joblib'))
            pred_results = joblib.load(os.path.join(MODEL_DIR, 'pred_model.joblib'))
            
            f.write("INSIGHT MODEL:\n")
            f.write(f"  Test Accuracy: {insight_results['test_accuracy']:.4f}\n")
            f.write(f"  Selected Features: {len(insight_results['selected_features'])}\n")
            
            if 'compression_stats' in insight_results:
                comp_stats = insight_results['compression_stats']
                if 'final_comparison' in comp_stats:
                    f.write(f"  Score Drop (Compression): {comp_stats['final_comparison']['total_score_drop']:.4f}\n")
            
            if 'performance_results' in insight_results:
                perf = insight_results['performance_results']
                if 'latency' in perf:
                    f.write(f"  Latency (mean): {perf['latency']['single_prediction']['mean_ms']:.2f}ms\n")
                if 'throughput' in perf:
                    f.write(f"  Throughput: {perf['throughput']['predictions_per_second']:.2f} pred/sec\n")
                f.write(f"  Performance Score: {perf['performance_score']:.2f}/100\n")
            
            f.write("\nPREDICTION MODEL:\n")
            f.write(f"  Test Accuracy: {pred_results['test_accuracy']:.4f}\n")
            f.write(f"  Feature Columns: {len(pred_results['feature_columns'])}\n")
            
            if 'performance_results' in pred_results:
                perf = pred_results['performance_results']
                if 'latency' in perf:
                    f.write(f"  Latency (mean): {perf['latency']['single_prediction']['mean_ms']:.2f}ms\n")
                if 'throughput' in perf:
                    f.write(f"  Throughput: {perf['throughput']['predictions_per_second']:.2f} pred/sec\n")
                f.write(f"  Performance Score: {perf['performance_score']:.2f}/100\n")
            
            f.write("\nPIPELINE COMPONENTS IMPLEMENTED:\n")
            f.write("  ✓ Data Sources & Collection\n")
            f.write("  ✓ Data Preprocessing & Cleaning\n")
            f.write("  ✓ Feature Engineering (30+ features)\n")
            f.write("  ✓ Feature Selection (RFE, K-Best, MI)\n")
            f.write("  ✓ Hyperparameter Optimization\n")
            f.write("  ✓ Model Compression (Quantization, Pruning)\n")
            f.write("  ✓ Performance Benchmarking\n")
            f.write("  ✓ Comprehensive Evaluation\n")
            
        except Exception as e:
            f.write(f"Error loading results: {e}\n")
    
    logger.info(f"Training summary saved to {summary_path}")

if __name__ == '__main__':
    try:
        logger.info("Starting comprehensive ML training pipeline...")
        
        # Train both models
        insight_results = train_insight_model()
        pred_results = train_prediction_model()
        
        # Generate summary
        generate_training_summary()
        
        logger.info("=== TRAINING PIPELINE COMPLETED SUCCESSFULLY ===")
        logger.info(f"Models saved to: {MODEL_DIR}")
        logger.info(f"Data artifacts saved to: {DATA_DIR}")
        
    except Exception as e:
        logger.error(f"Training pipeline failed: {e}")
        raise
