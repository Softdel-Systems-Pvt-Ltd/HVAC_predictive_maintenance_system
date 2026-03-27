import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

def create_sequences(data, sequence_length, forecast_horizon, features, labels):
    """
    Create sequences for time series forecasting
    
    Args:
        data: DataFrame with time series data
        sequence_length: Number of past time steps to use as input
        forecast_horizon: Number of future time steps to predict
        features: List of feature column names
        labels: List of label column names (or single string)
    
    Returns:
        X: Input sequences (n_samples, sequence_length, n_features)
        y: Target sequences (n_samples, forecast_horizon, n_labels)
    """
    X = []
    y = []
    
    # Convert labels to list if single string
    if isinstance(labels, str):
        labels = [labels]
    
    feature_data = data[features].values
    label_data = data[labels].values
    
    # Create sequences
    for i in range(len(data) - sequence_length - forecast_horizon + 1):
        # Input sequence
        X.append(feature_data[i:i + sequence_length])
        
        # Output sequence (future labels)
        y.append(label_data[i + sequence_length:i + sequence_length + forecast_horizon])
    
    return np.array(X), np.array(y)


def prepare_forecasting_data(data_path, features, labels, 
                            sequence_length=24, forecast_horizon=12,
                            test_size=0.2, val_size=0.1):
    """
    Prepare data for forecasting model training
    
    Args:
        data_path: Path to CSV file
        features: List of feature column names
        labels: List of label column names (or single string)
        sequence_length: Number of past time steps (e.g., 24 = 2 hours if 5-min intervals)
        forecast_horizon: Number of future time steps to predict (e.g., 12 = 1 hour)
        test_size: Proportion of data for testing
        val_size: Proportion of training data for validation
    
    Returns:
        X_train, X_val, X_test, y_train, y_val, y_test, scaler
    """
    # Load data
    data = pd.read_csv(data_path)
    
    # Convert timestamp to datetime if present
    if 'timestamp' in data.columns:
        data['timestamp'] = pd.to_datetime(data['timestamp'])
        data = data.sort_values('timestamp').reset_index(drop=True)
    
    # Create sequences
    X, y = create_sequences(data, sequence_length, forecast_horizon, features, labels)
    
    print(f"Created {len(X)} sequences")
    print(f"Input shape: {X.shape}")
    print(f"Output shape: {y.shape}")
    
    # Split data (time series split - no shuffling)
    n_samples = len(X)
    test_idx = int(n_samples * (1 - test_size))
    
    X_temp = X[:test_idx]
    X_test = X[test_idx:]
    y_temp = y[:test_idx]
    y_test = y[test_idx:]
    
    # Split training into train and validation
    val_idx = int(len(X_temp) * (1 - val_size))
    X_train = X_temp[:val_idx]
    X_val = X_temp[val_idx:]
    y_train = y_temp[:val_idx]
    y_val = y_temp[val_idx:]
    
    # Scale features
    scaler = StandardScaler()
    
    # Reshape for scaling
    n_train_samples, seq_len, n_features = X_train.shape
    X_train_reshaped = X_train.reshape(-1, n_features)
    X_train_scaled = scaler.fit_transform(X_train_reshaped)
    X_train = X_train_scaled.reshape(n_train_samples, seq_len, n_features)
    
    # Scale validation data
    n_val_samples = X_val.shape[0]
    X_val_reshaped = X_val.reshape(-1, n_features)
    X_val_scaled = scaler.transform(X_val_reshaped)
    X_val = X_val_scaled.reshape(n_val_samples, seq_len, n_features)
    
    # Scale test data
    n_test_samples = X_test.shape[0]
    X_test_reshaped = X_test.reshape(-1, n_features)
    X_test_scaled = scaler.transform(X_test_reshaped)
    X_test = X_test_scaled.reshape(n_test_samples, seq_len, n_features)
    
    print(f"\nTraining samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    print(f"Test samples: {len(X_test)}")
    
    return X_train, X_val, X_test, y_train, y_val, y_test, scaler


def create_sequences_with_degradation(data, sequence_length, forecast_horizon, 
                                      features, labels, include_degradation=True):
    """
    Create sequences with additional degradation features
    
    Args:
        data: DataFrame with time series data
        sequence_length: Number of past time steps
        forecast_horizon: Number of future time steps to predict
        features: List of feature column names
        labels: List of label column names
        include_degradation: Whether to add degradation indicators
    
    Returns:
        X: Input sequences with degradation features
        y: Target sequences
    """
    if include_degradation:
        # Add degradation indicators
        data = data.copy()
        
        # Rolling statistics as degradation indicators
        if 'sensor_temp' in features:
            data['temp_rolling_std'] = data['sensor_temp'].rolling(window=10, min_periods=1).std()
            data['temp_rolling_mean'] = data['sensor_temp'].rolling(window=10, min_periods=1).mean()
            features = features + ['temp_rolling_std', 'temp_rolling_mean']
        
        if 'sensor_pressure' in features:
            data['pressure_rolling_std'] = data['sensor_pressure'].rolling(window=10, min_periods=1).std()
            features = features + ['pressure_rolling_std']
        
        if 'runtime_hours' in features:
            data['runtime_delta'] = data['runtime_hours'].diff().fillna(0)
            features = features + ['runtime_delta']
        
        # Fill any NaN values
        data = data.fillna(method='bfill').fillna(0)
    
    return create_sequences(data, sequence_length, forecast_horizon, features, labels)


def prepare_real_time_forecast(recent_data, scaler, sequence_length=24):
    """
    Prepare recent data for real-time forecasting
    
    Args:
        recent_data: DataFrame with recent observations (at least sequence_length rows)
        scaler: Fitted StandardScaler
        sequence_length: Number of time steps needed
    
    Returns:
        X: Scaled input sequence ready for prediction (1, sequence_length, n_features)
    """
    if len(recent_data) < sequence_length:
        raise ValueError(f"Need at least {sequence_length} recent observations")
    
    # Take the most recent sequence_length rows
    recent_data = recent_data.tail(sequence_length)
    
    # Get feature values
    X = recent_data.values
    
    # Scale
    X_scaled = scaler.transform(X)
    
    # Reshape for model input (add batch dimension)
    X_scaled = X_scaled.reshape(1, sequence_length, -1)
    
    return X_scaled


def add_time_features(data):
    """
    Add time-based features from timestamp column
    
    Args:
        data: DataFrame with 'timestamp' column
    
    Returns:
        DataFrame with additional time features
    """
    if 'timestamp' not in data.columns:
        return data
    
    data = data.copy()
    data['timestamp'] = pd.to_datetime(data['timestamp'])
    
    # Extract time features
    data['hour'] = data['timestamp'].dt.hour
    data['day_of_week'] = data['timestamp'].dt.dayofweek
    data['month'] = data['timestamp'].dt.month
    
    # Cyclical encoding for hour (24-hour cycle)
    data['hour_sin'] = np.sin(2 * np.pi * data['hour'] / 24)
    data['hour_cos'] = np.cos(2 * np.pi * data['hour'] / 24)
    
    # Cyclical encoding for day of week
    data['dow_sin'] = np.sin(2 * np.pi * data['day_of_week'] / 7)
    data['dow_cos'] = np.cos(2 * np.pi * data['day_of_week'] / 7)
    
    return data
