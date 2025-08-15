import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional
import requests
import json
import os
from datetime import datetime, timedelta
import sqlite3
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataSource:
    def __init__(self, source_type: str, config: Dict):
        self.source_type = source_type
        self.config = config
        
    def fetch_data(self) -> pd.DataFrame:
        if self.source_type == 'csv':
            return pd.read_csv(self.config['path'])
        elif self.source_type == 'json':
            return pd.read_json(self.config['path'])
        elif self.source_type == 'api':
            return self._fetch_from_api()
        elif self.source_type == 'database':
            return self._fetch_from_database()
        elif self.source_type == 'synthetic':
            return self._generate_synthetic_data()
        else:
            raise ValueError(f"Unsupported source type: {self.source_type}")
    
    def _fetch_from_api(self) -> pd.DataFrame:
        try:
            response = requests.get(self.config['url'], 
                                  headers=self.config.get('headers', {}),
                                  timeout=30)
            response.raise_for_status()
            data = response.json()
            return pd.DataFrame(data)
        except Exception as e:
            logger.error(f"API fetch failed: {e}")
            return pd.DataFrame()
    
    def _fetch_from_database(self) -> pd.DataFrame:
        try:
            conn = sqlite3.connect(self.config['db_path'])
            df = pd.read_sql_query(self.config['query'], conn)
            conn.close()
            return df
        except Exception as e:
            logger.error(f"Database fetch failed: {e}")
            return pd.DataFrame()
    
    def _generate_synthetic_data(self) -> pd.DataFrame:
        np.random.seed(self.config.get('seed', 42))
        n_samples = self.config.get('n_samples', 10000)
        
        data = {
            'event_id': [f"E{i%10}" for i in range(n_samples)],
            'zone_id': [f"Z{i%5}" for i in range(n_samples)],
            'timestamp': [datetime.now() - timedelta(minutes=np.random.randint(0, 1440)) for _ in range(n_samples)],
            'latitude': np.random.normal(12.9716, 0.01, n_samples),
            'longitude': np.random.normal(77.5946, 0.01, n_samples),
            'density': np.random.exponential(5.0, n_samples),
            'flow_rate': np.random.normal(1.0, 0.3, n_samples),
            'temperature': np.random.normal(25.0, 5.0, n_samples),
            'humidity': np.random.normal(60.0, 15.0, n_samples),
            'crowd_speed': np.random.gamma(2, 2, n_samples),
            'noise_level': np.random.lognormal(3, 0.5, n_samples),
            'weather_condition': np.random.choice(['sunny', 'cloudy', 'rainy'], n_samples),
            'time_of_day': [(datetime.now() - timedelta(minutes=np.random.randint(0, 1440))).hour for _ in range(n_samples)],
            'day_of_week': [np.random.randint(0, 7) for _ in range(n_samples)],
            'is_weekend': [np.random.choice([0, 1], p=[0.7, 0.3]) for _ in range(n_samples)],
            'event_type': np.random.choice(['concert', 'sports', 'festival', 'conference'], n_samples),
            'venue_capacity': np.random.choice([1000, 5000, 10000, 20000], n_samples),
            'current_occupancy': np.random.randint(100, 15000, n_samples),
        }
        
        df = pd.DataFrame(data)
        df['occupancy_ratio'] = df['current_occupancy'] / df['venue_capacity']
        df['risk_level'] = ((df['density'] > 8) | 
                           (df['occupancy_ratio'] > 0.8) | 
                           (df['flow_rate'] < 0.3) |
                           (df['crowd_speed'] < 1.0)).astype(int)
        
        return df

class DataCollector:
    def __init__(self, sources: List[DataSource]):
        self.sources = sources
        
    def collect_all(self) -> pd.DataFrame:
        all_data = []
        for source in self.sources:
            try:
                data = source.fetch_data()
                if not data.empty:
                    all_data.append(data)
                    logger.info(f"Collected {len(data)} records from {source.source_type}")
            except Exception as e:
                logger.error(f"Failed to collect from {source.source_type}: {e}")
        
        if all_data:
            return pd.concat(all_data, ignore_index=True)
        return pd.DataFrame()
    
    def schedule_collection(self, interval_minutes: int = 60):
        import schedule
        import time
        
        def job():
            data = self.collect_all()
            if not data.empty:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                data.to_csv(f"data/raw/collected_data_{timestamp}.csv", index=False)
                logger.info(f"Saved {len(data)} records to disk")
        
        schedule.every(interval_minutes).minutes.do(job)
        
        while True:
            schedule.run_pending()
            time.sleep(1)

class LiveDataStream:
    def __init__(self, webhook_url: str, buffer_size: int = 1000):
        self.webhook_url = webhook_url
        self.buffer_size = buffer_size
        self.buffer = []
        
    def add_event(self, event_data: Dict):
        self.buffer.append({
            **event_data,
            'received_at': datetime.now().isoformat()
        })
        
        if len(self.buffer) >= self.buffer_size:
            self.flush_buffer()
    
    def flush_buffer(self):
        if self.buffer:
            df = pd.DataFrame(self.buffer)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            df.to_csv(f"data/streaming/stream_batch_{timestamp}.csv", index=False)
            logger.info(f"Flushed {len(self.buffer)} streaming events")
            self.buffer = []
    
    def process_iot_feed(self, sensor_data: Dict):
        processed_event = {
            'sensor_id': sensor_data.get('sensor_id'),
            'event_id': sensor_data.get('event_id'),
            'zone_id': sensor_data.get('zone_id'),
            'sensor_type': sensor_data.get('type', 'unknown'),
            'reading': sensor_data.get('value', 0),
            'location': sensor_data.get('coordinates', [0, 0]),
            'timestamp': sensor_data.get('timestamp', datetime.now().isoformat()),
            'quality_score': sensor_data.get('quality', 1.0)
        }
        self.add_event(processed_event)
        return processed_event
