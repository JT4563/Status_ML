import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple, Union, Optional
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, cross_val_score
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from skopt import BayesSearchCV
from skopt.space import Real, Integer, Categorical
import xgboost as xgb
import lightgbm as lgb
import joblib
import logging
import time

logger = logging.getLogger(__name__)

class HyperparameterTuner:
    def __init__(self):
        self.best_params = {}
        self.best_scores = {}
        self.best_models = {}
        
    def get_parameter_space(self, model_type: str) -> Dict[str, Any]:
        param_spaces = {
            'random_forest': {
                'n_estimators': [50, 100, 200, 300],
                'max_depth': [None, 10, 20, 30],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4],
                'max_features': ['sqrt', 'log2', None],
                'bootstrap': [True, False]
            },
            'xgboost': {
                'n_estimators': [50, 100, 200],
                'max_depth': [3, 6, 9],
                'learning_rate': [0.01, 0.1, 0.2],
                'subsample': [0.8, 0.9, 1.0],
                'colsample_bytree': [0.8, 0.9, 1.0],
                'reg_alpha': [0, 0.1, 1],
                'reg_lambda': [1, 1.5, 2]
            },
            'lightgbm': {
                'n_estimators': [50, 100, 200],
                'max_depth': [3, 6, 9],
                'learning_rate': [0.01, 0.1, 0.2],
                'num_leaves': [31, 62, 127],
                'feature_fraction': [0.8, 0.9, 1.0],
                'bagging_fraction': [0.8, 0.9, 1.0],
                'reg_alpha': [0, 0.1, 1],
                'reg_lambda': [0, 0.1, 1]
            },
            'logistic_regression': {
                'C': [0.001, 0.01, 0.1, 1, 10, 100],
                'penalty': ['l1', 'l2'],
                'solver': ['liblinear', 'saga'],
                'max_iter': [100, 500, 1000]
            },
            'svm': {
                'C': [0.1, 1, 10, 100],
                'kernel': ['linear', 'rbf', 'poly'],
                'gamma': ['scale', 'auto', 0.001, 0.01, 0.1, 1],
                'degree': [2, 3, 4]
            }
        }
        return param_spaces.get(model_type, {})
    
    def get_bayesian_space(self, model_type: str) -> Dict[str, Any]:
        bayesian_spaces = {
            'random_forest': {
                'n_estimators': Integer(50, 500),
                'max_depth': Integer(5, 50),
                'min_samples_split': Integer(2, 20),
                'min_samples_leaf': Integer(1, 10),
                'max_features': Categorical(['sqrt', 'log2', None])
            },
            'xgboost': {
                'n_estimators': Integer(50, 500),
                'max_depth': Integer(3, 15),
                'learning_rate': Real(0.01, 0.3, prior='log-uniform'),
                'subsample': Real(0.6, 1.0),
                'colsample_bytree': Real(0.6, 1.0),
                'reg_alpha': Real(0, 2),
                'reg_lambda': Real(1, 3)
            },
            'lightgbm': {
                'n_estimators': Integer(50, 500),
                'max_depth': Integer(3, 15),
                'learning_rate': Real(0.01, 0.3, prior='log-uniform'),
                'num_leaves': Integer(20, 200),
                'feature_fraction': Real(0.6, 1.0),
                'bagging_fraction': Real(0.6, 1.0),
                'reg_alpha': Real(0, 2),
                'reg_lambda': Real(0, 2)
            }
        }
        return bayesian_spaces.get(model_type, {})
    
    def grid_search_tuning(self, model, X_train: pd.DataFrame, y_train: pd.Series, 
                          model_type: str, cv: int = 5, scoring: str = 'accuracy',
                          n_jobs: int = -1) -> Tuple[Any, Dict[str, Any], float]:
        
        param_grid = self.get_parameter_space(model_type)
        
        logger.info(f"Starting grid search for {model_type} with {len(param_grid)} parameter combinations")
        start_time = time.time()
        
        grid_search = GridSearchCV(
            model, param_grid, cv=cv, scoring=scoring, 
            n_jobs=n_jobs, verbose=1, return_train_score=True
        )
        
        grid_search.fit(X_train, y_train)
        
        end_time = time.time()
        logger.info(f"Grid search completed in {end_time - start_time:.2f} seconds")
        logger.info(f"Best score: {grid_search.best_score_:.4f}")
        logger.info(f"Best parameters: {grid_search.best_params_}")
        
        self.best_params[model_type] = grid_search.best_params_
        self.best_scores[model_type] = grid_search.best_score_
        self.best_models[model_type] = grid_search.best_estimator_
        
        return grid_search.best_estimator_, grid_search.best_params_, grid_search.best_score_
    
    def random_search_tuning(self, model, X_train: pd.DataFrame, y_train: pd.Series,
                           model_type: str, n_iter: int = 100, cv: int = 5, 
                           scoring: str = 'accuracy', n_jobs: int = -1) -> Tuple[Any, Dict[str, Any], float]:
        
        param_distributions = self.get_parameter_space(model_type)
        
        logger.info(f"Starting random search for {model_type} with {n_iter} iterations")
        start_time = time.time()
        
        random_search = RandomizedSearchCV(
            model, param_distributions, n_iter=n_iter, cv=cv, 
            scoring=scoring, n_jobs=n_jobs, verbose=1, random_state=42
        )
        
        random_search.fit(X_train, y_train)
        
        end_time = time.time()
        logger.info(f"Random search completed in {end_time - start_time:.2f} seconds")
        logger.info(f"Best score: {random_search.best_score_:.4f}")
        logger.info(f"Best parameters: {random_search.best_params_}")
        
        self.best_params[model_type] = random_search.best_params_
        self.best_scores[model_type] = random_search.best_score_
        self.best_models[model_type] = random_search.best_estimator_
        
        return random_search.best_estimator_, random_search.best_params_, random_search.best_score_
    
    def bayesian_optimization(self, model, X_train: pd.DataFrame, y_train: pd.Series,
                            model_type: str, n_iter: int = 50, cv: int = 5,
                            scoring: str = 'accuracy', n_jobs: int = -1) -> Tuple[Any, Dict[str, Any], float]:
        
        search_spaces = self.get_bayesian_space(model_type)
        
        logger.info(f"Starting Bayesian optimization for {model_type} with {n_iter} iterations")
        start_time = time.time()
        
        bayes_search = BayesSearchCV(
            model, search_spaces, n_iter=n_iter, cv=cv,
            scoring=scoring, n_jobs=n_jobs, verbose=1, random_state=42
        )
        
        bayes_search.fit(X_train, y_train)
        
        end_time = time.time()
        logger.info(f"Bayesian optimization completed in {end_time - start_time:.2f} seconds")
        logger.info(f"Best score: {bayes_search.best_score_:.4f}")
        logger.info(f"Best parameters: {bayes_search.best_params_}")
        
        self.best_params[model_type] = bayes_search.best_params_
        self.best_scores[model_type] = bayes_search.best_score_
        self.best_models[model_type] = bayes_search.best_estimator_
        
        return bayes_search.best_estimator_, bayes_search.best_params_, bayes_search.best_score_
    
    def auto_tune(self, models: Dict[str, Any], X_train: pd.DataFrame, y_train: pd.Series,
                  method: str = 'random', **kwargs) -> Dict[str, Tuple[Any, Dict[str, Any], float]]:
        
        results = {}
        
        for model_name, model in models.items():
            logger.info(f"Tuning {model_name}...")
            
            try:
                if method == 'grid':
                    best_model, best_params, best_score = self.grid_search_tuning(
                        model, X_train, y_train, model_name, **kwargs
                    )
                elif method == 'random':
                    best_model, best_params, best_score = self.random_search_tuning(
                        model, X_train, y_train, model_name, **kwargs
                    )
                elif method == 'bayesian':
                    best_model, best_params, best_score = self.bayesian_optimization(
                        model, X_train, y_train, model_name, **kwargs
                    )
                else:
                    raise ValueError(f"Unknown tuning method: {method}")
                
                results[model_name] = (best_model, best_params, best_score)
                
            except Exception as e:
                logger.error(f"Failed to tune {model_name}: {e}")
                results[model_name] = (model, {}, 0.0)
        
        return results
    
    def compare_models(self, results: Dict[str, Tuple[Any, Dict[str, Any], float]]) -> str:
        comparison_df = pd.DataFrame([
            {'Model': name, 'Best_Score': score, 'Best_Params': str(params)}
            for name, (model, params, score) in results.items()
        ]).sort_values('Best_Score', ascending=False)
        
        logger.info("Model comparison results:")
        logger.info(comparison_df.to_string(index=False))
        
        best_model_name = comparison_df.iloc[0]['Model']
        logger.info(f"Best model: {best_model_name} with score: {comparison_df.iloc[0]['Best_Score']:.4f}")
        
        return best_model_name
    
    def save_tuning_results(self, filepath: str):
        results = {
            'best_params': self.best_params,
            'best_scores': self.best_scores,
            'best_models': self.best_models
        }
        joblib.dump(results, filepath)
        logger.info(f"Tuning results saved to {filepath}")
    
    def load_tuning_results(self, filepath: str):
        results = joblib.load(filepath)
        self.best_params = results['best_params']
        self.best_scores = results['best_scores']
        self.best_models = results['best_models']
        logger.info(f"Tuning results loaded from {filepath}")

class ModelOptimizer:
    def __init__(self):
        self.tuner = HyperparameterTuner()
        
    def optimize_models(self, X_train: pd.DataFrame, y_train: pd.Series, 
                       X_val: pd.DataFrame, y_val: pd.Series,
                       task_type: str = 'classification') -> Dict[str, Any]:
        
        if task_type == 'classification':
            models = {
                'random_forest': RandomForestClassifier(random_state=42),
                'xgboost': xgb.XGBClassifier(random_state=42, eval_metric='logloss'),
                'lightgbm': lgb.LGBMClassifier(random_state=42, verbose=-1),
                'logistic_regression': LogisticRegression(random_state=42)
            }
        else:
            models = {
                'random_forest': RandomForestRegressor(random_state=42),
                'xgboost': xgb.XGBRegressor(random_state=42),
                'lightgbm': lgb.LGBMRegressor(random_state=42, verbose=-1)
            }
        
        logger.info("Starting hyperparameter optimization...")
        
        tuning_results = self.tuner.auto_tune(models, X_train, y_train, method='random', n_iter=50)
        
        best_model_name = self.tuner.compare_models(tuning_results)
        
        best_model = tuning_results[best_model_name][0]
        
        validation_results = self.evaluate_on_validation(best_model, X_val, y_val, task_type)
        
        return {
            'best_model': best_model,
            'best_model_name': best_model_name,
            'tuning_results': tuning_results,
            'validation_results': validation_results
        }
    
    def evaluate_on_validation(self, model, X_val: pd.DataFrame, y_val: pd.Series, 
                             task_type: str = 'classification') -> Dict[str, float]:
        
        y_pred = model.predict(X_val)
        
        if task_type == 'classification':
            metrics = {
                'accuracy': accuracy_score(y_val, y_pred),
                'precision': precision_score(y_val, y_pred, average='weighted', zero_division=0),
                'recall': recall_score(y_val, y_pred, average='weighted', zero_division=0),
                'f1': f1_score(y_val, y_pred, average='weighted', zero_division=0)
            }
            
            if hasattr(model, 'predict_proba'):
                y_prob = model.predict_proba(X_val)
                if y_prob.shape[1] == 2:
                    metrics['roc_auc'] = roc_auc_score(y_val, y_prob[:, 1])
                else:
                    metrics['roc_auc'] = roc_auc_score(y_val, y_prob, multi_class='ovr', average='weighted')
        else:
            from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
            metrics = {
                'mse': mean_squared_error(y_val, y_pred),
                'rmse': np.sqrt(mean_squared_error(y_val, y_pred)),
                'mae': mean_absolute_error(y_val, y_pred),
                'r2': r2_score(y_val, y_pred)
            }
        
        logger.info("Validation metrics:")
        for metric, value in metrics.items():
            logger.info(f"{metric}: {value:.4f}")
        
        return metrics
