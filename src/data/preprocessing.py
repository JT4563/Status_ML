import pandas as pd
import numpy as np
from typing import Tuple, Optional, Dict, Any
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib
import logging

logger = logging.getLogger(__name__)

class DataCleaner:
    def __init__(self):
        self.imputers = {}
        self.encoders = {}
        self.scalers = {}
        
    def remove_duplicates(self, df: pd.DataFrame, subset: Optional[list] = None) -> pd.DataFrame:
        initial_count = len(df)
        df_clean = df.drop_duplicates(subset=subset)
        removed_count = initial_count - len(df_clean)
        logger.info(f"Removed {removed_count} duplicate records")
        return df_clean
    
    def handle_nulls(self, df: pd.DataFrame, strategy: str = 'auto') -> pd.DataFrame:
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        categorical_columns = df.select_dtypes(include=['object']).columns
        
        if strategy == 'auto':
            for col in numeric_columns:
                null_ratio = df[col].isnull().sum() / len(df)
                if null_ratio > 0.5:
                    df = df.drop(columns=[col])
                    logger.info(f"Dropped column {col} with {null_ratio:.2%} null values")
                elif null_ratio > 0.1:
                    imputer = KNNImputer(n_neighbors=5)
                    df[col] = imputer.fit_transform(df[[col]]).flatten()
                    self.imputers[col] = imputer
                else:
                    df[col] = df[col].fillna(df[col].median())
            
            for col in categorical_columns:
                null_ratio = df[col].isnull().sum() / len(df)
                if null_ratio > 0.5:
                    df = df.drop(columns=[col])
                    logger.info(f"Dropped column {col} with {null_ratio:.2%} null values")
                else:
                    df[col] = df[col].fillna(df[col].mode()[0] if not df[col].mode().empty else 'unknown')
        
        return df
    
    def remove_invalid_entries(self, df: pd.DataFrame, validation_rules: Dict[str, Any]) -> pd.DataFrame:
        initial_count = len(df)
        
        for column, rules in validation_rules.items():
            if column not in df.columns:
                continue
                
            if 'min_value' in rules:
                df = df[df[column] >= rules['min_value']]
            if 'max_value' in rules:
                df = df[df[column] <= rules['max_value']]
            if 'valid_values' in rules:
                df = df[df[column].isin(rules['valid_values'])]
            if 'regex' in rules:
                df = df[df[column].str.match(rules['regex'], na=False)]
        
        removed_count = initial_count - len(df)
        logger.info(f"Removed {removed_count} invalid entries")
        return df
    
    def handle_outliers(self, df: pd.DataFrame, method: str = 'iqr', z_threshold: float = 3.0) -> pd.DataFrame:
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_columns:
            if method == 'iqr':
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                outliers_mask = (df[col] < lower_bound) | (df[col] > upper_bound)
                df.loc[outliers_mask, col] = np.nan
                df[col] = df[col].fillna(df[col].median())
                
            elif method == 'zscore':
                z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
                outliers_mask = z_scores > z_threshold
                df.loc[outliers_mask, col] = np.nan
                df[col] = df[col].fillna(df[col].median())
        
        return df

class DataNormalizer:
    def __init__(self):
        self.scalers = {}
        
    def normalize_numerical(self, df: pd.DataFrame, method: str = 'standard') -> pd.DataFrame:
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        
        if method == 'standard':
            scaler = StandardScaler()
        elif method == 'minmax':
            scaler = MinMaxScaler()
        else:
            raise ValueError(f"Unknown normalization method: {method}")
        
        df[numeric_columns] = scaler.fit_transform(df[numeric_columns])
        self.scalers[method] = scaler
        
        return df
    
    def encode_categorical(self, df: pd.DataFrame, encoding_method: str = 'onehot') -> pd.DataFrame:
        categorical_columns = df.select_dtypes(include=['object']).columns
        
        for col in categorical_columns:
            if encoding_method == 'label':
                encoder = LabelEncoder()
                df[col] = encoder.fit_transform(df[col].astype(str))
                self.encoders[col] = encoder
                
            elif encoding_method == 'onehot':
                encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
                encoded_data = encoder.fit_transform(df[[col]])
                feature_names = [f"{col}_{category}" for category in encoder.categories_[0]]
                
                encoded_df = pd.DataFrame(encoded_data, columns=feature_names, index=df.index)
                df = pd.concat([df.drop(columns=[col]), encoded_df], axis=1)
                self.encoders[col] = encoder
        
        return df

class DataAugmentor:
    @staticmethod
    def augment_numerical_features(df: pd.DataFrame, noise_factor: float = 0.1) -> pd.DataFrame:
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        augmented_rows = []
        
        for _, row in df.iterrows():
            augmented_row = row.copy()
            for col in numeric_columns:
                noise = np.random.normal(0, abs(row[col]) * noise_factor)
                augmented_row[col] = row[col] + noise
            augmented_rows.append(augmented_row)
        
        augmented_df = pd.DataFrame(augmented_rows)
        return pd.concat([df, augmented_df], ignore_index=True)
    
    @staticmethod
    def augment_time_series(df: pd.DataFrame, time_col: str, shift_hours: int = 1) -> pd.DataFrame:
        if time_col not in df.columns:
            return df
            
        augmented_df = df.copy()
        augmented_df[time_col] = pd.to_datetime(augmented_df[time_col]) + pd.Timedelta(hours=shift_hours)
        
        return pd.concat([df, augmented_df], ignore_index=True)

class DataPreprocessor:
    def __init__(self):
        self.cleaner = DataCleaner()
        self.normalizer = DataNormalizer()
        self.augmentor = DataAugmentor()
        self.preprocessing_pipeline = None
        
    def create_preprocessing_pipeline(self, df: pd.DataFrame) -> Pipeline:
        numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_columns = df.select_dtypes(include=['object']).columns.tolist()
        
        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='constant', fill_value='unknown')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])
        
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, numeric_columns),
                ('cat', categorical_transformer, categorical_columns)
            ]
        )
        
        self.preprocessing_pipeline = Pipeline([
            ('preprocessor', preprocessor)
        ])
        
        return self.preprocessing_pipeline
    
    def fit_transform(self, df: pd.DataFrame, validation_rules: Dict = None) -> pd.DataFrame:
        validation_rules = validation_rules or {
            'density': {'min_value': 0, 'max_value': 100},
            'flow_rate': {'min_value': 0, 'max_value': 10},
            'occupancy_ratio': {'min_value': 0, 'max_value': 1},
            'latitude': {'min_value': -90, 'max_value': 90},
            'longitude': {'min_value': -180, 'max_value': 180}
        }
        
        df_processed = df.copy()
        
        df_processed = self.cleaner.remove_duplicates(df_processed)
        df_processed = self.cleaner.handle_nulls(df_processed)
        df_processed = self.cleaner.remove_invalid_entries(df_processed, validation_rules)
        df_processed = self.cleaner.handle_outliers(df_processed)
        
        if len(df_processed) < len(df) * 0.5:
            logger.warning(f"Data preprocessing removed more than 50% of records. Original: {len(df)}, Processed: {len(df_processed)}")
        
        return df_processed
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.preprocessing_pipeline is None:
            raise ValueError("Pipeline not fitted. Call fit_transform first.")
        
        numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_columns = df.select_dtypes(include=['object']).columns.tolist()
        
        transformed_data = self.preprocessing_pipeline.transform(df)
        
        feature_names = (numeric_columns + 
                        [f"{col}_{cat}" for col in categorical_columns 
                         for cat in self.preprocessing_pipeline.named_steps['preprocessor']
                         .named_transformers_['cat']
                         .named_steps['onehot'].categories_[categorical_columns.index(col)]])
        
        return pd.DataFrame(transformed_data, columns=feature_names, index=df.index)
    
    def save_pipeline(self, filepath: str):
        joblib.dump({
            'pipeline': self.preprocessing_pipeline,
            'cleaner': self.cleaner,
            'normalizer': self.normalizer
        }, filepath)
    
    def load_pipeline(self, filepath: str):
        saved_objects = joblib.load(filepath)
        self.preprocessing_pipeline = saved_objects['pipeline']
        self.cleaner = saved_objects['cleaner']
        self.normalizer = saved_objects['normalizer']
