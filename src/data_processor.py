"""
HVAC Predictive Maintenance System
Data Processing Utilities Module

This module handles data loading, preprocessing, and feature engineering
for the HVAC predictive maintenance system.
"""

import pandas as pd
import numpy as np
import yaml
import joblib
from datetime import datetime, timedelta
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import os


class HVACDataProcessor:
    """
    Processes HVAC sensor data for predictive maintenance.
    """
    
    def __init__(self, config_path='config.yaml'):
        """Initialize with configuration."""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.scaler = None
        self.feature_columns = None
        
    def load_data(self, file_path=None):
        """
        Load HVAC dataset from CSV.
        
        Args:
            file_path: Path to CSV file (uses config if None)
            
        Returns:
            DataFrame with parsed timestamps
        """
        if file_path is None:
            file_path = self.config['data']['raw_path']
        
        print(f"📂 Loading data from: {file_path}")
        
        # Check if file exists
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"❌ Data file not found: {file_path}\n"
                                  f"   Please check the path in config.yaml")
        
        # Read CSV - try different delimiters
        try:
            df = pd.read_csv(file_path)
            # Check if it was read correctly (multiple columns)
            if len(df.columns) == 1 and ';' in df.columns[0]:
                print("⚠️ Detected semicolon delimiter, reloading...")
                df = pd.read_csv(file_path, sep=';')
        except Exception as e:
            # Try with semicolon delimiter
            try:
                df = pd.read_csv(file_path, sep=';')
            except:
                raise ValueError(f"❌ Could not read CSV file: {e}")
        
        print(f"📋 Available columns: {list(df.columns)}")
        
        # Parse timestamp column
        timestamp_col = self.config['processing']['timestamp_col']
        
        # Standardize column names (remove spaces, handle variations)
        df.columns = df.columns.str.strip()
        
        # Check if timestamp column exists
        if timestamp_col not in df.columns:
            # Try to find timestamp column with different names
            possible_names = ['timestamp', 'Timestamp', 'date', 'Date', 'datetime', 
                            'DateTime', 'time', 'Time', 'ts', 'Ts']
            
            found_col = None
            for name in possible_names:
                if name in df.columns:
                    found_col = name
                    print(f"⚠️ Found timestamp column as '{name}' instead of '{timestamp_col}'")
                    break
            
            if found_col:
                # Rename to standard name
                standard_name = 'timestamp'
                df = df.rename(columns={found_col: standard_name})
                print(f"✅ Renamed '{found_col}' to '{standard_name}'")
                # Update config reference
                timestamp_col = standard_name
            else:
                raise KeyError(f"❌ Timestamp column '{timestamp_col}' not found!\n"
                             f"   Available columns: {list(df.columns)}\n"
                             f"   Please update 'timestamp_col' in config.yaml or rename your column")
        
        # Parse timestamp
        try:
            df[timestamp_col] = pd.to_datetime(df[timestamp_col], utc=True)
        except Exception as e:
            raise ValueError(f"❌ Could not parse timestamp column '{timestamp_col}': {e}\n"
                           f"   First few values: {df[timestamp_col].head().tolist()}")
        
        # Sort by timestamp and keep timestamp as column (don't set as index yet)
        df = df.sort_values(timestamp_col).reset_index(drop=True)
        
        # Store the timestamp column name for later use
        self.timestamp_col = timestamp_col
        
        print(f"✅ Loaded {len(df):,} rows × {len(df.columns)} columns")
        print(f"📅 Date range: {df[timestamp_col].min()} to {df[timestamp_col].max()}")
        
        return df
    
    def check_data_quality(self, df):
        """
        Check data quality and return diagnostics.
        
        Args:
            df: Input DataFrame
            
        Returns:
            Dictionary with quality metrics
        """
        print("\n🔍 Checking data quality...")
        
        quality = {
            'total_rows': len(df),
            'missing_values': df.isnull().sum().to_dict(),
            'duplicates': df.duplicated().sum(),
            'date_range': {
                'start': str(df[self.config['processing']['timestamp_col']].min()),
                'end': str(df[self.config['processing']['timestamp_col']].max()),
                'duration_days': (df[self.config['processing']['timestamp_col']].max() - 
                                 df[self.config['processing']['timestamp_col']].min()).days
            }
        }
        
        # Check time intervals
        time_diffs = df[self.config['processing']['timestamp_col']].diff()
        quality['time_gaps'] = len(time_diffs[time_diffs > pd.Timedelta(minutes=15)])
        
        return quality
    
    def handle_missing_values(self, df):
        """
        Handle missing values in the dataset.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with handled missing values
        """
        print("\n🧹 Handling missing values...")
        
        missing_before = df.isnull().sum().sum()
        
        # Forward fill for time series data
        df = df.ffill()
        
        # Backward fill for remaining
        df = df.bfill()
        
        # Fill any remaining with 0
        df = df.fillna(0)
        
        missing_after = df.isnull().sum().sum()
        print(f"✅ Cleaned {missing_before - missing_after} missing values")
        
        return df
    
    def engineer_features(self, df):
        """
        Create engineered features from raw data.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with additional engineered features
        """
        print("\n🔧 Engineering features...")
        
        df_processed = df.copy()
        
        # Use the timestamp column we stored during load
        timestamp_col = getattr(self, 'timestamp_col', 'timestamp')
        
        # Verify timestamp column exists and is datetime
        if timestamp_col not in df_processed.columns:
            raise KeyError(f"❌ Timestamp column '{timestamp_col}' not found in DataFrame!\n"
                         f"   Available columns: {list(df_processed.columns)}")
        
        # Ensure it's datetime type
        if not pd.api.types.is_datetime64_any_dtype(df_processed[timestamp_col]):
            df_processed[timestamp_col] = pd.to_datetime(df_processed[timestamp_col], utc=True)
        
        # 1. Time-based features
        df_processed['hour'] = df_processed[timestamp_col].dt.hour
        df_processed['day_of_week'] = df_processed[timestamp_col].dt.dayofweek
        df_processed['day_of_year'] = df_processed[timestamp_col].dt.dayofyear
        df_processed['month'] = df_processed[timestamp_col].dt.month
        df_processed['week_of_year'] = df_processed[timestamp_col].dt.isocalendar().week.astype(int)
        df_processed['is_weekend'] = (df_processed['day_of_week'] >= 5).astype(int)
        df_processed['is_business_hours'] = ((df_processed['hour'] >= 8) & 
                                            (df_processed['hour'] <= 18)).astype(int)
        
        # Cyclical encoding
        df_processed['hour_sin'] = np.sin(2 * np.pi * df_processed['hour'] / 24)
        df_processed['hour_cos'] = np.cos(2 * np.pi * df_processed['hour'] / 24)
        df_processed['day_sin'] = np.sin(2 * np.pi * df_processed['day_of_week'] / 7)
        df_processed['day_cos'] = np.cos(2 * np.pi * df_processed['day_of_week'] / 7)
        
        # Get numeric columns (exclude timestamp)
        numeric_cols = df_processed.select_dtypes(include=[np.number]).columns.tolist()
        # Remove time features we just created
        time_features = ['hour', 'day_of_week', 'day_of_year', 'month', 'week_of_year', 
                        'is_weekend', 'is_business_hours', 'hour_sin', 'hour_cos', 
                        'day_sin', 'day_cos']
        base_features = [col for col in numeric_cols if col not in time_features]
        
        # Select key features for rolling stats (first 5 to avoid too many features)
        key_features = base_features[:min(5, len(base_features))]
        
        # 2. Rolling statistics
        if self.config['features']['rolling_windows']:
            for col in key_features:
                for window in self.config['features']['rolling_windows']:
                    df_processed[f'{col}_rolling_mean_{window}'] = df_processed[col].rolling(
                        window=window, min_periods=1).mean()
                    df_processed[f'{col}_rolling_std_{window}'] = df_processed[col].rolling(
                        window=window, min_periods=1).std()
        
        # 3. Lag features
        if self.config['features']['lag_periods']:
            for col in key_features:
                for lag in self.config['features']['lag_periods']:
                    df_processed[f'{col}_lag_{lag}'] = df_processed[col].shift(lag)
        
        # 4. Rate of change
        if self.config['features']['rate_of_change']:
            for col in key_features:
                df_processed[f'{col}_rate_of_change'] = df_processed[col].diff()
        
        # Fill NaN values created by lag and rolling operations
        df_processed = df_processed.bfill()
        df_processed = df_processed.fillna(0)
        
        new_features = len(df_processed.columns) - len(df.columns)
        print(f"✅ Created {new_features} new features")
        print(f"📊 Total features: {len(df_processed.columns)}")
        
        return df_processed
    
    def create_sequences(self, df, target_col=None):
        """
        Create sequences for LSTM training.
        
        Args:
            df: Input DataFrame
            target_col: Target column name (if None, creates for anomaly detection)
            
        Returns:
            X (sequences), y (targets), feature_names
        """
        print("\n📊 Creating sequences for LSTM...")
        
        sequence_length = self.config['processing']['sequence_length']
        timestamp_col = self.config['processing']['timestamp_col']
        
        # Get feature columns (exclude timestamp)
        feature_cols = [col for col in df.columns if col != timestamp_col]
        
        if target_col and target_col in df.columns:
            feature_cols = [col for col in feature_cols if col != target_col]
        
        # Prepare data
        feature_data = df[feature_cols].values
        
        sequences = []
        targets = []
        
        for i in range(len(df) - sequence_length):
            # Create sequence
            seq = feature_data[i:i + sequence_length]
            sequences.append(seq)
            
            # Create target
            if target_col:
                target = df[target_col].iloc[i + sequence_length]
            else:
                # For anomaly detection, use next value
                target = feature_data[i + sequence_length]
            
            targets.append(target)
        
        X = np.array(sequences)
        y = np.array(targets)
        
        print(f"✅ Created {len(X):,} sequences")
        print(f"📐 Sequence shape: {X.shape}")
        print(f"🎯 Target shape: {y.shape}")
        
        return X, y, feature_cols
    
    def normalize_data(self, df, scaler_type='standard', fit=True):
        """
        Normalize numerical features.
        
        Args:
            df: Input DataFrame
            scaler_type: 'standard' or 'minmax'
            fit: Whether to fit the scaler
            
        Returns:
            Normalized DataFrame, scaler
        """
        print(f"\n📏 Normalizing data ({scaler_type})...")
        
        timestamp_col = self.config['processing']['timestamp_col']
        
        # Separate timestamp
        timestamps = df[timestamp_col]
        feature_cols = [col for col in df.columns if col != timestamp_col]
        
        # Initialize scaler
        if fit or self.scaler is None:
            if scaler_type == 'standard':
                self.scaler = StandardScaler()
            else:
                self.scaler = MinMaxScaler()
            
            # Fit and transform
            normalized_data = self.scaler.fit_transform(df[feature_cols])
        else:
            # Only transform
            normalized_data = self.scaler.transform(df[feature_cols])
        
        # Create DataFrame
        df_normalized = pd.DataFrame(
            normalized_data,
            columns=feature_cols,
            index=df.index
        )
        df_normalized.insert(0, timestamp_col, timestamps)
        
        self.feature_columns = feature_cols
        
        print("✅ Normalization complete")
        
        return df_normalized, self.scaler
    
    def save_scaler(self, scaler, filename='data_scaler.pkl'):
        """Save scaler to file."""
        scaler_dir = self.config['models']['scalers_dir']
        os.makedirs(scaler_dir, exist_ok=True)
        
        filepath = os.path.join(scaler_dir, filename)
        joblib.dump(scaler, filepath)
        print(f"💾 Scaler saved: {filepath}")
    
    def load_scaler(self, filename='data_scaler.pkl'):
        """Load scaler from file."""
        scaler_dir = self.config['models']['scalers_dir']
        filepath = os.path.join(scaler_dir, filename)
        
        self.scaler = joblib.load(filepath)
        print(f"✅ Scaler loaded: {filepath}")
        return self.scaler
    
    def process_pipeline(self, df=None, save_processed=True):
        """
        Complete processing pipeline.
        
        Args:
            df: Input DataFrame (loads from config if None)
            save_processed: Whether to save processed data
            
        Returns:
            Processed DataFrame, scaler
        """
        print("\n" + "="*80)
        print("🚀 STARTING DATA PROCESSING PIPELINE")
        print("="*80)
        
        # Load data
        if df is None:
            df = self.load_data()
        
        # Check quality
        quality = self.check_data_quality(df)
        
        # Handle missing values
        df = self.handle_missing_values(df)
        
        # Engineer features
        df = self.engineer_features(df)
        
        # Normalize
        df_normalized, scaler = self.normalize_data(df)
        
        # Save if requested
        if save_processed:
            processed_dir = self.config['data']['processed_dir']
            os.makedirs(processed_dir, exist_ok=True)
            
            output_path = os.path.join(processed_dir, 'hvac_processed.csv')
            df_normalized.to_csv(output_path, index=False)
            print(f"\n💾 Processed data saved: {output_path}")
            
            # Save scaler
            self.save_scaler(scaler)
        
        print("\n" + "="*80)
        print("✅ DATA PROCESSING PIPELINE COMPLETE")
        print("="*80)
        
        return df_normalized, scaler


def load_config(config_path='config.yaml'):
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


if __name__ == "__main__":
    # Test the processor
    processor = HVACDataProcessor()
    df_processed, scaler = processor.process_pipeline()
    
    print(f"\n📊 Final shape: {df_processed.shape}")
    print(f"📋 Columns: {list(df_processed.columns[:10])}...")
