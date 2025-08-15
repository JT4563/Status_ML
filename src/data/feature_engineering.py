import pandas as pd
import numpy as np
from typing import List, Tuple, Dict, Any
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif, RFE
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedShuffleSplit
import logging

logger = logging.getLogger(__name__)

class FeatureEngineer:
    def __init__(self):
        self.feature_selectors = {}
        self.feature_transformers = {}
        
    def create_temporal_features(self, df: pd.DataFrame, timestamp_col: str = 'timestamp') -> pd.DataFrame:
        if timestamp_col not in df.columns:
            return df
            
        df = df.copy()
        df[timestamp_col] = pd.to_datetime(df[timestamp_col])
        
        df['hour'] = df[timestamp_col].dt.hour
        df['day_of_week'] = df[timestamp_col].dt.dayofweek
        df['month'] = df[timestamp_col].dt.month
        df['is_weekend'] = (df[timestamp_col].dt.dayofweek >= 5).astype(int)
        df['is_night'] = ((df[timestamp_col].dt.hour >= 22) | (df[timestamp_col].dt.hour <= 6)).astype(int)
        df['is_rush_hour'] = ((df[timestamp_col].dt.hour >= 7) & (df[timestamp_col].dt.hour <= 9) |
                             (df[timestamp_col].dt.hour >= 17) & (df[timestamp_col].dt.hour <= 19)).astype(int)
        
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        
        return df
    
    def create_geospatial_features(self, df: pd.DataFrame, lat_col: str = 'latitude', lon_col: str = 'longitude') -> pd.DataFrame:
        if lat_col not in df.columns or lon_col not in df.columns:
            return df
            
        df = df.copy()
        
        center_lat, center_lon = df[lat_col].median(), df[lon_col].median()
        
        df['distance_from_center'] = np.sqrt((df[lat_col] - center_lat)**2 + (df[lon_col] - center_lon)**2)
        
        df['lat_lon_interaction'] = df[lat_col] * df[lon_col]
        
        df['lat_squared'] = df[lat_col] ** 2
        df['lon_squared'] = df[lon_col] ** 2
        
        df = self._create_grid_features(df, lat_col, lon_col)
        
        return df
    
    def _create_grid_features(self, df: pd.DataFrame, lat_col: str, lon_col: str, grid_size: int = 10) -> pd.DataFrame:
        lat_min, lat_max = df[lat_col].min(), df[lat_col].max()
        lon_min, lon_max = df[lon_col].min(), df[lon_col].max()
        
        lat_bins = np.linspace(lat_min, lat_max, grid_size + 1)
        lon_bins = np.linspace(lon_min, lon_max, grid_size + 1)
        
        df['lat_grid'] = pd.cut(df[lat_col], bins=lat_bins, labels=False, include_lowest=True)
        df['lon_grid'] = pd.cut(df[lon_col], bins=lon_bins, labels=False, include_lowest=True)
        df['grid_cell'] = df['lat_grid'] * grid_size + df['lon_grid']
        
        return df
    
    def create_density_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        
        if 'density' in df.columns and 'flow_rate' in df.columns:
            df['density_flow_ratio'] = df['density'] / (df['flow_rate'] + 1e-8)
            df['density_squared'] = df['density'] ** 2
            df['flow_squared'] = df['flow_rate'] ** 2
            df['density_flow_product'] = df['density'] * df['flow_rate']
        
        if 'current_occupancy' in df.columns and 'venue_capacity' in df.columns:
            df['occupancy_ratio'] = df['current_occupancy'] / df['venue_capacity']
            df['remaining_capacity'] = df['venue_capacity'] - df['current_occupancy']
            df['capacity_utilization'] = df['occupancy_ratio']
            df['is_overcrowded'] = (df['occupancy_ratio'] > 0.8).astype(int)
        
        return df
    
    def create_crowd_dynamics_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        
        if 'crowd_speed' in df.columns:
            df['speed_category'] = pd.cut(df['crowd_speed'], 
                                        bins=[0, 1, 3, 5, np.inf], 
                                        labels=['very_slow', 'slow', 'moderate', 'fast'])
            df['is_crowd_moving'] = (df['crowd_speed'] > 0.5).astype(int)
        
        if 'noise_level' in df.columns:
            df['noise_category'] = pd.cut(df['noise_level'], 
                                        bins=[0, 50, 70, 85, np.inf], 
                                        labels=['quiet', 'moderate', 'loud', 'very_loud'])
            df['is_noisy'] = (df['noise_level'] > 70).astype(int)
        
        if 'temperature' in df.columns and 'humidity' in df.columns:
            df['heat_index'] = df['temperature'] + 0.5 * df['humidity']
            df['comfort_score'] = 100 - abs(df['temperature'] - 22) - abs(df['humidity'] - 50)
            df['is_uncomfortable'] = (df['comfort_score'] < 50).astype(int)
        
        return df
    
    def create_risk_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        
        risk_factors = []
        
        if 'density' in df.columns:
            risk_factors.append((df['density'] > df['density'].quantile(0.8)).astype(int))
        
        if 'occupancy_ratio' in df.columns:
            risk_factors.append((df['occupancy_ratio'] > 0.8).astype(int))
        
        if 'flow_rate' in df.columns:
            risk_factors.append((df['flow_rate'] < df['flow_rate'].quantile(0.2)).astype(int))
        
        if 'crowd_speed' in df.columns:
            risk_factors.append((df['crowd_speed'] < 1.0).astype(int))
        
        if risk_factors:
            df['risk_factor_count'] = sum(risk_factors)
            df['multiple_risk_factors'] = (df['risk_factor_count'] >= 2).astype(int)
        
        return df
    
    def create_interaction_features(self, df: pd.DataFrame, feature_pairs: List[Tuple[str, str]] = None) -> pd.DataFrame:
        df = df.copy()
        
        if feature_pairs is None:
            feature_pairs = [
                ('density', 'flow_rate'),
                ('occupancy_ratio', 'crowd_speed'),
                ('temperature', 'humidity'),
                ('hour', 'day_of_week'),
                ('noise_level', 'crowd_speed')
            ]
        
        for feat1, feat2 in feature_pairs:
            if feat1 in df.columns and feat2 in df.columns:
                df[f'{feat1}_{feat2}_interaction'] = df[feat1] * df[feat2]
                df[f'{feat1}_{feat2}_ratio'] = df[feat1] / (df[feat2] + 1e-8)
        
        return df
    
    def create_statistical_features(self, df: pd.DataFrame, group_cols: List[str] = None) -> pd.DataFrame:
        if group_cols is None:
            group_cols = ['event_id', 'zone_id']
        
        df = df.copy()
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        for group_col in group_cols:
            if group_col in df.columns:
                for num_col in numeric_cols:
                    if num_col != group_col:
                        group_stats = df.groupby(group_col)[num_col].agg(['mean', 'std', 'min', 'max'])
                        group_stats.columns = [f'{group_col}_{num_col}_{stat}' for stat in group_stats.columns]
                        df = df.merge(group_stats, left_on=group_col, right_index=True, how='left')
        
        return df
    
    def apply_all_feature_engineering(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("Starting feature engineering...")
        
        df = self.create_temporal_features(df)
        df = self.create_geospatial_features(df)
        df = self.create_density_features(df)
        df = self.create_crowd_dynamics_features(df)
        df = self.create_risk_indicators(df)
        df = self.create_interaction_features(df)
        df = self.create_statistical_features(df)
        
        initial_features = len([col for col in df.columns if col not in ['risk_level', 'timestamp']])
        logger.info(f"Feature engineering completed. Total features: {initial_features}")
        
        return df

class FeatureSelector:
    def __init__(self):
        self.selectors = {}
        
    def select_k_best(self, X: pd.DataFrame, y: pd.Series, k: int = 20, score_func=f_classif) -> Tuple[pd.DataFrame, List[str]]:
        selector = SelectKBest(score_func=score_func, k=k)
        X_selected = selector.fit_transform(X, y)
        
        selected_features = X.columns[selector.get_support()].tolist()
        self.selectors['k_best'] = selector
        
        logger.info(f"Selected {len(selected_features)} features using SelectKBest")
        return pd.DataFrame(X_selected, columns=selected_features, index=X.index), selected_features
    
    def select_mutual_info(self, X: pd.DataFrame, y: pd.Series, k: int = 20) -> Tuple[pd.DataFrame, List[str]]:
        selector = SelectKBest(score_func=mutual_info_classif, k=k)
        X_selected = selector.fit_transform(X, y)
        
        selected_features = X.columns[selector.get_support()].tolist()
        self.selectors['mutual_info'] = selector
        
        logger.info(f"Selected {len(selected_features)} features using Mutual Information")
        return pd.DataFrame(X_selected, columns=selected_features, index=X.index), selected_features
    
    def select_rfe(self, X: pd.DataFrame, y: pd.Series, n_features: int = 20) -> Tuple[pd.DataFrame, List[str]]:
        estimator = RandomForestClassifier(n_estimators=50, random_state=42)
        selector = RFE(estimator, n_features_to_select=n_features)
        X_selected = selector.fit_transform(X, y)
        
        selected_features = X.columns[selector.get_support()].tolist()
        self.selectors['rfe'] = selector
        
        logger.info(f"Selected {len(selected_features)} features using RFE")
        return pd.DataFrame(X_selected, columns=selected_features, index=X.index), selected_features
    
    def select_by_importance(self, X: pd.DataFrame, y: pd.Series, threshold: float = 0.01) -> Tuple[pd.DataFrame, List[str]]:
        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        rf.fit(X, y)
        
        feature_importance = pd.DataFrame({
            'feature': X.columns,
            'importance': rf.feature_importances_
        }).sort_values('importance', ascending=False)
        
        selected_features = feature_importance[feature_importance['importance'] >= threshold]['feature'].tolist()
        
        logger.info(f"Selected {len(selected_features)} features with importance >= {threshold}")
        return X[selected_features], selected_features

class DimensionalityReducer:
    def __init__(self):
        self.reducers = {}
        
    def apply_pca(self, X: pd.DataFrame, n_components: float = 0.95) -> Tuple[pd.DataFrame, PCA]:
        pca = PCA(n_components=n_components, random_state=42)
        X_reduced = pca.fit_transform(X)
        
        feature_names = [f'PC{i+1}' for i in range(X_reduced.shape[1])]
        X_reduced_df = pd.DataFrame(X_reduced, columns=feature_names, index=X.index)
        
        self.reducers['pca'] = pca
        logger.info(f"PCA reduced features from {X.shape[1]} to {X_reduced.shape[1]} (explained variance: {pca.explained_variance_ratio_.sum():.3f})")
        
        return X_reduced_df, pca

class DataSplitter:
    @staticmethod
    def train_validation_test_split(X: pd.DataFrame, y: pd.Series, 
                                  train_size: float = 0.7, 
                                  val_size: float = 0.15, 
                                  test_size: float = 0.15,
                                  stratify: bool = True,
                                  random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
        
        assert abs(train_size + val_size + test_size - 1.0) < 1e-6, "Split sizes must sum to 1.0"
        
        stratify_param = y if stratify else None
        
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=stratify_param
        )
        
        val_size_adjusted = val_size / (train_size + val_size)
        stratify_temp = y_temp if stratify else None
        
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size_adjusted, random_state=random_state, stratify=stratify_temp
        )
        
        logger.info(f"Data split - Train: {len(X_train)}, Validation: {len(X_val)}, Test: {len(X_test)}")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    @staticmethod
    def stratified_split(X: pd.DataFrame, y: pd.Series, n_splits: int = 5, random_state: int = 42):
        splitter = StratifiedShuffleSplit(n_splits=n_splits, test_size=0.2, random_state=random_state)
        
        for train_idx, test_idx in splitter.split(X, y):
            X_train_fold = X.iloc[train_idx]
            X_test_fold = X.iloc[test_idx]
            y_train_fold = y.iloc[train_idx]
            y_test_fold = y.iloc[test_idx]
            
            yield X_train_fold, X_test_fold, y_train_fold, y_test_fold
