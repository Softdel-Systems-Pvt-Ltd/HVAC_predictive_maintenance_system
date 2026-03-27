"""
Example: Quick demonstration of forecasting functionality
"""

import pandas as pd
import numpy as np
from forecasting_data_processing import prepare_forecasting_data, create_sequences
from forecasting_model import (
    build_lstm_forecasting_model,
    train_forecasting_model,
    calculate_time_to_failure
)

# Configuration for quick demo
DATA_PATH = 'hvac_large_dataset.csv'
SEQUENCE_LENGTH = 24  # Increased for demo (2 hours)
FORECAST_HORIZON = 6   # 30 minutes ahead
EPOCHS = 10            # Quick training

print("=" * 80)
print("FORECASTING DEMO - Quick Example")
print("=" * 80)

# Step 1: Load and prepare data
print("\n1. Loading data...")
sensor_features = ['sensor_temp', 'sensor_pressure', 'sensor_humidity']
equipment_label = 'equipment_failure'

X_train, X_val, X_test, y_train, y_val, y_test, scaler = prepare_forecasting_data(
    DATA_PATH,
    features=sensor_features,
    labels=equipment_label,
    sequence_length=SEQUENCE_LENGTH,
    forecast_horizon=FORECAST_HORIZON,
    test_size=0.2,
    val_size=0.1
)

print(f"✓ Data prepared")
print(f"  Training samples: {len(X_train)}")
print(f"  Input shape: {X_train.shape}")
print(f"  Output shape: {y_train.shape}")

# Step 2: Build model
print("\n2. Building LSTM model...")
input_shape = (SEQUENCE_LENGTH, len(sensor_features))
model = build_lstm_forecasting_model(
    input_shape=input_shape,
    forecast_horizon=FORECAST_HORIZON,
    output_dim=1
)
print(f"✓ Model built with {model.count_params():,} parameters")

# Step 3: Train model (quick training for demo)
print(f"\n3. Training model for {EPOCHS} epochs...")
model, history = train_forecasting_model(
    model, X_train, y_train, X_val, y_val,
    epochs=EPOCHS,
    batch_size=64
)
print("✓ Training complete")

# Step 4: Make predictions
print("\n4. Making predictions on test data...")
sample_idx = 0
X_sample = X_test[sample_idx:sample_idx+1]
y_true = y_test[sample_idx]

predictions = model.predict(X_sample, verbose=0)
predictions = predictions[0]  # Remove batch dimension

print(f"\n{'=' * 80}")
print("PREDICTION RESULTS")
print(f"{'=' * 80}")

# Show predictions vs actual
print("\nPredicted vs Actual Failures (next 30 minutes):")
print(f"{'Time Step':<12} {'Predicted':<15} {'Actual':<10} {'Match':<10}")
print("-" * 50)

for step in range(FORECAST_HORIZON):
    pred_prob = predictions[step, 0]
    pred_binary = 1 if pred_prob > 0.5 else 0
    actual = int(y_true[step, 0])
    match = "✓" if pred_binary == actual else "✗"
    
    print(f"Step {step+1:2d} (t+{(step+1)*5:2d}m)  {pred_prob:.3f} ({pred_binary})      {actual}        {match}")

# Calculate time to failure
ttf_info = calculate_time_to_failure(predictions, threshold=0.5)

print(f"\n{'=' * 80}")
print("TIME TO FAILURE ANALYSIS")
print(f"{'=' * 80}")

for output_key, info in ttf_info.items():
    if info.get('time_to_failure_minutes'):
        print(f"\n⚠ FAILURE PREDICTED!")
        print(f"  Time to Failure: {info['time_to_failure_minutes']} minutes")
        print(f"  Time to Failure: {info['time_to_failure_hours']:.2f} hours")
        print(f"  Failure Probability: {info['failure_probability']:.1%}")
        print(f"  Failure Step: {info['failure_step'] + 1}")
    else:
        print(f"\n✓ No failure predicted in forecast horizon")
        print(f"  Max Probability: {info['failure_probability']:.1%}")
        print(f"  Status: {info.get('status', 'System operating normally')}")

# Model performance summary
print(f"\n{'=' * 80}")
print("MODEL PERFORMANCE")
print(f"{'=' * 80}")

loss, accuracy, precision, recall = model.evaluate(X_test, y_test, verbose=0)
f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

print(f"\nTest Set Metrics:")
print(f"  Accuracy:  {accuracy:.4f}")
print(f"  Precision: {precision:.4f}")
print(f"  Recall:    {recall:.4f}")
print(f"  F1 Score:  {f1:.4f}")

print(f"\n{'=' * 80}")
print("Demo complete! Run 'python train_forecasting.py' for full training.")
print(f"{'=' * 80}")
