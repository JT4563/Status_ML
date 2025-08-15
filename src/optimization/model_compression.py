import numpy as np
import pandas as pd
from typing import Any, Dict, Tuple, Optional
import joblib
import pickle
import os
import logging
from sklearn.ensemble import RandomForestClassifier
import tensorflow as tf

logger = logging.getLogger(__name__)

class ModelCompressor:
    def __init__(self):
        self.compression_stats = {}
        
    def quantize_sklearn_model(self, model: Any, X_sample: pd.DataFrame, 
                             quantization_bits: int = 8) -> Tuple[Any, Dict[str, Any]]:
        
        if not hasattr(model, 'tree_') and not hasattr(model, 'estimators_'):
            logger.warning("Model quantization only supported for tree-based models")
            return model, {}
        
        original_size = self._get_model_size(model)
        
        if hasattr(model, 'estimators_'):
            quantized_model = self._quantize_forest(model, quantization_bits)
        else:
            quantized_model = self._quantize_tree(model, quantization_bits)
        
        compressed_size = self._get_model_size(quantized_model)
        compression_ratio = original_size / compressed_size if compressed_size > 0 else 1.0
        
        stats = {
            'original_size_mb': original_size / (1024 * 1024),
            'compressed_size_mb': compressed_size / (1024 * 1024),
            'compression_ratio': compression_ratio,
            'quantization_bits': quantization_bits
        }
        
        self.compression_stats['quantization'] = stats
        logger.info(f"Model quantized: {stats['compression_ratio']:.2f}x compression")
        
        return quantized_model, stats
    
    def _quantize_forest(self, model: Any, bits: int) -> Any:
        quantized_model = type(model)(**model.get_params())
        quantized_model.estimators_ = []
        
        for estimator in model.estimators_:
            quantized_estimator = self._quantize_tree(estimator, bits)
            quantized_model.estimators_.append(quantized_estimator)
        
        quantized_model.n_estimators = len(quantized_model.estimators_)
        quantized_model.classes_ = model.classes_
        quantized_model.n_classes_ = model.n_classes_
        quantized_model.n_features_in_ = model.n_features_in_
        
        return quantized_model
    
    def _quantize_tree(self, tree_model: Any, bits: int) -> Any:
        if hasattr(tree_model, 'tree_'):
            tree = tree_model.tree_
            
            threshold_range = np.max(tree.threshold) - np.min(tree.threshold[tree.threshold != -2])
            value_range = np.max(tree.value) - np.min(tree.value)
            
            quantization_factor_threshold = (2 ** bits - 1) / threshold_range
            quantization_factor_value = (2 ** bits - 1) / value_range
            
            quantized_threshold = np.round(tree.threshold * quantization_factor_threshold) / quantization_factor_threshold
            quantized_value = np.round(tree.value * quantization_factor_value) / quantization_factor_value
            
            tree.threshold = quantized_threshold
            tree.value = quantized_value
        
        return tree_model
    
    def prune_sklearn_model(self, model: Any, X_val: pd.DataFrame, y_val: pd.Series,
                          pruning_threshold: float = 0.01) -> Tuple[Any, Dict[str, Any]]:
        
        if not hasattr(model, 'estimators_'):
            logger.warning("Model pruning only supported for ensemble models")
            return model, {}
        
        original_estimators = len(model.estimators_)
        original_score = model.score(X_val, y_val)
        
        estimator_scores = []
        for i, estimator in enumerate(model.estimators_):
            score = estimator.score(X_val, y_val)
            estimator_scores.append((i, score))
        
        estimator_scores.sort(key=lambda x: x[1], reverse=True)
        
        pruned_estimators = []
        current_score = 0
        
        for i, (idx, score) in enumerate(estimator_scores):
            pruned_estimators.append(model.estimators_[idx])
            
            temp_model = type(model)(**model.get_params())
            temp_model.estimators_ = pruned_estimators
            temp_model.n_estimators = len(pruned_estimators)
            
            current_score = temp_model.score(X_val, y_val)
            
            if original_score - current_score > pruning_threshold:
                pruned_estimators.pop()
                break
        
        pruned_model = type(model)(**model.get_params())
        pruned_model.estimators_ = pruned_estimators
        pruned_model.n_estimators = len(pruned_estimators)
        pruned_model.classes_ = model.classes_
        pruned_model.n_classes_ = model.n_classes_
        pruned_model.n_features_in_ = model.n_features_in_
        
        final_score = pruned_model.score(X_val, y_val)
        
        stats = {
            'original_estimators': original_estimators,
            'pruned_estimators': len(pruned_estimators),
            'reduction_ratio': original_estimators / len(pruned_estimators),
            'original_score': original_score,
            'pruned_score': final_score,
            'score_drop': original_score - final_score
        }
        
        self.compression_stats['pruning'] = stats
        logger.info(f"Model pruned: {stats['reduction_ratio']:.2f}x reduction, score drop: {stats['score_drop']:.4f}")
        
        return pruned_model, stats
    
    def distill_model(self, teacher_model: Any, X_train: pd.DataFrame, y_train: pd.Series,
                     X_val: pd.DataFrame, y_val: pd.Series, 
                     student_params: Dict[str, Any] = None) -> Tuple[Any, Dict[str, Any]]:
        
        if student_params is None:
            student_params = {'n_estimators': 10, 'max_depth': 5}
        
        teacher_probs = teacher_model.predict_proba(X_train)
        
        student_model = RandomForestClassifier(**student_params, random_state=42)
        student_model.fit(X_train, teacher_probs.argmax(axis=1))
        
        teacher_score = teacher_model.score(X_val, y_val)
        student_score = student_model.score(X_val, y_val)
        
        teacher_size = self._get_model_size(teacher_model)
        student_size = self._get_model_size(student_model)
        
        stats = {
            'teacher_score': teacher_score,
            'student_score': student_score,
            'score_drop': teacher_score - student_score,
            'teacher_size_mb': teacher_size / (1024 * 1024),
            'student_size_mb': student_size / (1024 * 1024),
            'size_reduction': teacher_size / student_size
        }
        
        self.compression_stats['distillation'] = stats
        logger.info(f"Model distilled: {stats['size_reduction']:.2f}x size reduction, score drop: {stats['score_drop']:.4f}")
        
        return student_model, stats
    
    def compress_model_file(self, model: Any, filepath: str, compression_method: str = 'joblib') -> Dict[str, Any]:
        
        original_path = f"{filepath}_original.pkl"
        compressed_path = f"{filepath}_compressed.{compression_method}"
        
        if compression_method == 'joblib':
            joblib.dump(model, original_path)
            joblib.dump(model, compressed_path, compress=9)
        elif compression_method == 'pickle':
            with open(original_path, 'wb') as f:
                pickle.dump(model, f)
            with open(compressed_path, 'wb') as f:
                pickle.dump(model, f, protocol=pickle.HIGHEST_PROTOCOL)
        
        original_size = os.path.getsize(original_path)
        compressed_size = os.path.getsize(compressed_path)
        
        stats = {
            'original_size_mb': original_size / (1024 * 1024),
            'compressed_size_mb': compressed_size / (1024 * 1024),
            'compression_ratio': original_size / compressed_size,
            'method': compression_method
        }
        
        os.remove(original_path)
        
        logger.info(f"File compressed: {stats['compression_ratio']:.2f}x reduction using {compression_method}")
        
        return stats
    
    def _get_model_size(self, model: Any) -> int:
        
        import sys
        import pickle
        
        try:
            serialized = pickle.dumps(model)
            return len(serialized)
        except:
            return sys.getsizeof(model)
    
    def apply_all_compression(self, model: Any, X_train: pd.DataFrame, y_train: pd.Series,
                            X_val: pd.DataFrame, y_val: pd.Series,
                            compression_config: Dict[str, Any] = None) -> Tuple[Any, Dict[str, Any]]:
        
        if compression_config is None:
            compression_config = {
                'quantize': True,
                'prune': True,
                'distill': False,
                'quantization_bits': 8,
                'pruning_threshold': 0.01
            }
        
        compressed_model = model
        all_stats = {}
        
        if compression_config.get('quantize', False):
            compressed_model, quant_stats = self.quantize_sklearn_model(
                compressed_model, X_train, compression_config.get('quantization_bits', 8)
            )
            all_stats['quantization'] = quant_stats
        
        if compression_config.get('prune', False):
            compressed_model, prune_stats = self.prune_sklearn_model(
                compressed_model, X_val, y_val, compression_config.get('pruning_threshold', 0.01)
            )
            all_stats['pruning'] = prune_stats
        
        if compression_config.get('distill', False):
            compressed_model, distill_stats = self.distill_model(
                model, X_train, y_train, X_val, y_val
            )
            all_stats['distillation'] = distill_stats
        
        final_score = compressed_model.score(X_val, y_val)
        original_score = model.score(X_val, y_val)
        
        all_stats['final_comparison'] = {
            'original_score': original_score,
            'compressed_score': final_score,
            'total_score_drop': original_score - final_score
        }
        
        logger.info(f"Compression complete. Total score drop: {all_stats['final_comparison']['total_score_drop']:.4f}")
        
        return compressed_model, all_stats

class TensorFlowCompressor:
    def __init__(self):
        self.compression_stats = {}
    
    def quantize_tensorflow_model(self, model_path: str, output_path: str) -> Dict[str, Any]:
        try:
            converter = tf.lite.TFLiteConverter.from_saved_model(model_path)
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            
            quantized_model = converter.convert()
            
            with open(output_path, 'wb') as f:
                f.write(quantized_model)
            
            original_size = self._get_tf_model_size(model_path)
            quantized_size = os.path.getsize(output_path)
            
            stats = {
                'original_size_mb': original_size / (1024 * 1024),
                'quantized_size_mb': quantized_size / (1024 * 1024),
                'compression_ratio': original_size / quantized_size
            }
            
            logger.info(f"TensorFlow model quantized: {stats['compression_ratio']:.2f}x compression")
            return stats
            
        except Exception as e:
            logger.error(f"TensorFlow quantization failed: {e}")
            return {}
    
    def _get_tf_model_size(self, model_path: str) -> int:
        total_size = 0
        for dirpath, dirnames, filenames in os.walk(model_path):
            for filename in filenames:
                filepath = os.path.join(dirpath, filename)
                total_size += os.path.getsize(filepath)
        return total_size
