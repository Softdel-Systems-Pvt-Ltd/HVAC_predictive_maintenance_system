"""
Train forecasting models for predictive maintenance of HVAC systems

This script trains LSTM-based models to predict future failures based on
historical sensor readings and equipment data.
"""

import os
import json
import joblib
import numpy as np
from datetime import datetime
from forecasting_data_processing import prepare_forecasting_data, add_time_features
from forecasting_model import (
    build_lstm_forecasting_model,
    build_gru_forecasting_model,
    build_cnn_lstm_forecasting_model,
    train_forecasting_model,
    evaluate_forecasting_model
)

# Configuration
DATA_PATH = 'hvac_large_dataset.csv'
MODELS_DIR = 'models'
SEQUENCE_LENGTH = 48  # 4 hours of data (5-min intervals) - Increased for better accuracy
FORECAST_HORIZON = 12  # Predict 1 hour ahead (5-min intervals)
EPOCHS = 50
BATCH_SIZE = 32

# Ensure models directory exists
os.makedirs(MODELS_DIR, exist_ok=True)

# Define features for different forecasting levels
sensor_features = ['sensor_temp', 'sensor_pressure', 'sensor_humidity']
equipment_features = sensor_features + ['runtime_hours', 'load_factor']
system_features = equipment_features + ['zone_temp_avg', 'zone_humidity_avg']

# Define labels
sensor_labels = ['sensor_temp_failure', 'sensor_pressure_failure', 'sensor_humidity_failure']
equipment_label = 'equipment_failure'
system_label = 'hvac_failure'


def train_sensor_forecasting_model():
    """Train forecasting model for sensor-level failures"""
    print("=" * 80)
    print("TRAINING SENSOR-LEVEL FORECASTING MODEL")
    print("=" * 80)
    
    # Prepare data
    X_train, X_val, X_test, y_train, y_val, y_test, scaler = prepare_forecasting_data(
        DATA_PATH,
        features=sensor_features,
        labels=sensor_labels,
        sequence_length=SEQUENCE_LENGTH,
        forecast_horizon=FORECAST_HORIZON
    )
    
    # Build model
    input_shape = (SEQUENCE_LENGTH, len(sensor_features))
    model = build_lstm_forecasting_model(
        input_shape=input_shape,
        forecast_horizon=FORECAST_HORIZON,
        output_dim=len(sensor_labels)
    )
    
    print(f"\nModel architecture:")
    model.summary()
    
    # Train model
    print(f"\nTraining model...")
    model, history = train_forecasting_model(
        model, X_train, y_train, X_val, y_val,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE
    )
    
    # Evaluate model
    print(f"\nEvaluating model on test set...")
    test_metrics = evaluate_forecasting_model(model, X_test, y_test)
    
    print(f"\nTest Metrics:")
    for metric, value in test_metrics.items():
        print(f"  {metric}: {value:.4f}")
    
    # Save model and scaler
    model.save(os.path.join(MODELS_DIR, 'forecast_sensor.h5'))
    joblib.dump(scaler, os.path.join(MODELS_DIR, 'forecast_scaler_sensor.pkl'))
    
    # Save metrics
    with open('forecast_sensor_metrics.json', 'w') as f:
        json.dump(test_metrics, f, indent=2)
    
    # Save configuration
    config = {
        'sequence_length': SEQUENCE_LENGTH,
        'forecast_horizon': FORECAST_HORIZON,
        'features': sensor_features,
        'labels': sensor_labels,
        'model_type': 'LSTM',
        'trained_date': datetime.now().isoformat()
    }
    with open(os.path.join(MODELS_DIR, 'forecast_sensor_config.json'), 'w') as f:
        json.dump(config, f, indent=2)
    
    print(f"\n✓ Sensor forecasting model saved")
    return test_metrics


def train_equipment_forecasting_model():
    """Train forecasting model for equipment-level failures"""
    print("\n" + "=" * 80)
    print("TRAINING EQUIPMENT-LEVEL FORECASTING MODEL")
    print("=" * 80)
    
    # Prepare data
    X_train, X_val, X_test, y_train, y_val, y_test, scaler = prepare_forecasting_data(
        DATA_PATH,
        features=equipment_features,
        labels=equipment_label,
        sequence_length=SEQUENCE_LENGTH,
        forecast_horizon=FORECAST_HORIZON
    )
    
    # Build model (using GRU for variety)
    input_shape = (SEQUENCE_LENGTH, len(equipment_features))
    model = build_gru_forecasting_model(
        input_shape=input_shape,
        forecast_horizon=FORECAST_HORIZON,
        output_dim=1
    )
    
    print(f"\nModel architecture:")
    model.summary()
    
    # Train model
    print(f"\nTraining model...")
    model, history = train_forecasting_model(
        model, X_train, y_train, X_val, y_val,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE
    )
    
    # Evaluate model
    print(f"\nEvaluating model on test set...")
    test_metrics = evaluate_forecasting_model(model, X_test, y_test)
    
    print(f"\nTest Metrics:")
    for metric, value in test_metrics.items():
        print(f"  {metric}: {value:.4f}")
    
    # Save model and scaler
    model.save(os.path.join(MODELS_DIR, 'forecast_equipment.h5'))
    joblib.dump(scaler, os.path.join(MODELS_DIR, 'forecast_scaler_equipment.pkl'))
    
    # Save metrics
    with open('forecast_equipment_metrics.json', 'w') as f:
        json.dump(test_metrics, f, indent=2)
    
    # Save configuration
    config = {
        'sequence_length': SEQUENCE_LENGTH,
        'forecast_horizon': FORECAST_HORIZON,
        'features': equipment_features,
        'labels': [equipment_label],
        'model_type': 'GRU',
        'trained_date': datetime.now().isoformat()
    }
    with open(os.path.join(MODELS_DIR, 'forecast_equipment_config.json'), 'w') as f:
        json.dump(config, f, indent=2)
    
    print(f"\n✓ Equipment forecasting model saved")
    return test_metrics


def train_system_forecasting_model():
    """Train forecasting model for system-level failures"""
    print("\n" + "=" * 80)
    print("TRAINING SYSTEM-LEVEL FORECASTING MODEL")
    print("=" * 80)
    
    # Prepare data
    X_train, X_val, X_test, y_train, y_val, y_test, scaler = prepare_forecasting_data(
        DATA_PATH,
        features=system_features,
        labels=system_label,
        sequence_length=SEQUENCE_LENGTH,
        forecast_horizon=FORECAST_HORIZON
    )
    
    # Build model (using CNN-LSTM hybrid)
    input_shape = (SEQUENCE_LENGTH, len(system_features))
    model = build_cnn_lstm_forecasting_model(
        input_shape=input_shape,
        forecast_horizon=FORECAST_HORIZON,
        output_dim=1
    )
    
    print(f"\nModel architecture:")
    model.summary()
    
    # Train model
    print(f"\nTraining model...")
    model, history = train_forecasting_model(
        model, X_train, y_train, X_val, y_val,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE
    )
    
    # Evaluate model
    print(f"\nEvaluating model on test set...")
    test_metrics = evaluate_forecasting_model(model, X_test, y_test)
    
    print(f"\nTest Metrics:")
    for metric, value in test_metrics.items():
        print(f"  {metric}: {value:.4f}")
    
    # Save model and scaler
    model.save(os.path.join(MODELS_DIR, 'forecast_system.h5'))
    joblib.dump(scaler, os.path.join(MODELS_DIR, 'forecast_scaler_system.pkl'))
    
    # Save metrics
    with open('forecast_system_metrics.json', 'w') as f:
        json.dump(test_metrics, f, indent=2)
    
    # Save configuration
    config = {
        'sequence_length': SEQUENCE_LENGTH,
        'forecast_horizon': FORECAST_HORIZON,
        'features': system_features,
        'labels': [system_label],
        'model_type': 'CNN-LSTM',
        'trained_date': datetime.now().isoformat()
    }
    with open(os.path.join(MODELS_DIR, 'forecast_system_config.json'), 'w') as f:
        json.dump(config, f, indent=2)
    
    print(f"\n✓ System forecasting model saved")
    return test_metrics


if __name__ == '__main__':
    print("=" * 80)
    print("HVAC PREDICTIVE MAINTENANCE - FORECASTING MODEL TRAINING")
    print("=" * 80)
    print(f"Data: {DATA_PATH}")
    print(f"Sequence Length: {SEQUENCE_LENGTH} steps ({SEQUENCE_LENGTH * 5} minutes)")
    print(f"Forecast Horizon: {FORECAST_HORIZON} steps ({FORECAST_HORIZON * 5} minutes)")
    print(f"Epochs: {EPOCHS}")
    print(f"Batch Size: {BATCH_SIZE}")
    print("=" * 80)
    
    # Train all models
    results = {}
    
    try:
        results['sensor'] = train_sensor_forecasting_model()
    except Exception as e:
        print(f"\n✗ Error training sensor model: {e}")
        results['sensor'] = None
    
    try:
        results['equipment'] = train_equipment_forecasting_model()
    except Exception as e:
        print(f"\n✗ Error training equipment model: {e}")
        results['equipment'] = None
    
    try:
        results['system'] = train_system_forecasting_model()
    except Exception as e:
        print(f"\n✗ Error training system model: {e}")
        results['system'] = None
    
    # Print summary
    print("\n" + "=" * 80)
    print("TRAINING SUMMARY")
    print("=" * 80)
    for model_name, metrics in results.items():
        if metrics:
            print(f"\n{model_name.upper()} Model:")
            print(f"  Accuracy: {metrics['accuracy']:.4f}")
            print(f"  Precision: {metrics['precision']:.4f}")
            print(f"  Recall: {metrics['recall']:.4f}")
            print(f"  F1 Score: {metrics['f1_score']:.4f}")
        else:
            print(f"\n{model_name.upper()} Model: Training failed")
    
    print("\n" + "=" * 80)
    print("All forecasting models trained successfully!")
    print("=" * 80)
