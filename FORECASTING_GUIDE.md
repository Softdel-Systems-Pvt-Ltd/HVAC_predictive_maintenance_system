# HVAC Predictive Maintenance - Forecasting Guide

## Overview

This system now includes **future forecasting** capabilities for predictive maintenance. Using LSTM, GRU, and CNN-LSTM models, it can predict HVAC failures **before they occur**, allowing proactive maintenance scheduling.

## Key Features

### 🔮 Time Series Forecasting
- **LSTM Models** - Capture long-term temporal dependencies
- **GRU Models** - Lightweight alternative with faster training
- **CNN-LSTM Hybrid** - Combines pattern detection with temporal modeling

### 📊 Multi-Level Predictions
1. **Sensor Level** - Predicts temperature, pressure, and humidity sensor failures
2. **Equipment Level** - Forecasts equipment component failures  
3. **System Level** - Predicts overall HVAC system failures

### ⏰ Forecasting Capabilities
- **Default Forecast Horizon**: 1 hour (12 time steps of 5 minutes each)
- **Input Sequence**: 2 hours of historical data (24 time steps)
- **Time to Failure**: Estimates when failures will occur
- **Maintenance Scheduling**: Provides urgency-based recommendations

## Quick Start

### 1. Train Forecasting Models

```bash
python train_forecasting.py
```

This will train three forecasting models:
- `models/forecast_sensor.h5` - Sensor failure forecasting
- `models/forecast_equipment.h5` - Equipment failure forecasting  
- `models/forecast_system.h5` - System failure forecasting

**Training Configuration:**
- Sequence Length: 24 steps (2 hours)
- Forecast Horizon: 12 steps (1 hour)
- Epochs: 50 (with early stopping)
- Batch Size: 32

### 2. Make Predictions

```bash
# Predict using system-level model
python predict_maintenance.py --csv hvac_large_dataset.csv --model system

# Predict using sensor-level model
python predict_maintenance.py --csv hvac_large_dataset.csv --model sensor --samples 3

# Predict using equipment model
python predict_maintenance.py --csv hvac_large_dataset.csv --model equipment
```

### 3. Interpret Results

The system provides:

```
MAINTENANCE RECOMMENDATIONS:
────────────────────────────────────────────────────────────────────

  Component: HVAC System
  Urgency: HIGH
  Time to Failure: 1.25 hours
  Failure Probability: 87.3%
  Action: Schedule maintenance within 1 hour
  Details: Full system diagnostic required. Check all subsystems.
```

## Urgency Levels

| Urgency | Time to Failure | Action Required |
|---------|----------------|-----------------|
| **CRITICAL** | < 1 hour | Immediate maintenance |
| **HIGH** | 1-2 hours | Schedule within 1 hour |
| **MEDIUM** | 2-4 hours | Schedule within 4 hours |
| **LOW** | > 4 hours | Preventive maintenance |
| **MONITORING** | No failure predicted | Continue monitoring |
| **HEALTHY** | System normal | No action needed |

## Model Architecture

### Sensor-Level Model (LSTM)
```
Input: (24 timesteps, 3 features) → LSTM(128) → LSTM(64) → Dense → Output: (12 timesteps, 3 failures)
```

### Equipment-Level Model (GRU)
```
Input: (24 timesteps, 5 features) → GRU(128) → GRU(64) → Dense → Output: (12 timesteps, 1 failure)
```

### System-Level Model (CNN-LSTM)
```
Input: (24 timesteps, 8 features) → Conv1D → LSTM(64) → LSTM(32) → Dense → Output: (12 timesteps, 1 failure)
```

## Advanced Usage

### Programmatic Usage

```python
from predict_maintenance import PredictiveMaintenanceSystem
import pandas as pd

# Initialize system
pms = PredictiveMaintenanceSystem()

# Load recent data (need at least 24 rows)
recent_data = pd.read_csv('hvac_large_dataset.csv').tail(24)

# Make prediction
result = pms.predict_from_recent_data(recent_data, model_type='system')

# Access predictions
print(f"Time to failure: {result['time_to_failure']}")
print(f"Recommendations: {result['recommendations']}")
```

### Custom Configuration

Modify parameters in `train_forecasting.py`:

```python
SEQUENCE_LENGTH = 48   # 4 hours of history
FORECAST_HORIZON = 24  # Predict 2 hours ahead
EPOCHS = 100           # More training epochs
BATCH_SIZE = 64        # Larger batches
```

### Real-Time Integration

```python
from predict_maintenance import PredictiveMaintenanceSystem
from forecasting_data_processing import prepare_real_time_forecast
import pandas as pd

pms = PredictiveMaintenanceSystem()

# Simulate real-time monitoring
while True:
    # Get latest 24 readings from sensors
    recent_readings = get_sensor_readings(last=24)
    recent_df = pd.DataFrame(recent_readings)
    
    # Predict failures
    result = pms.predict_from_recent_data(recent_df, model_type='system')
    
    # Check for critical alerts
    for rec in result['recommendations']:
        if rec['urgency'] in ['CRITICAL', 'HIGH']:
            send_alert(rec)
            schedule_maintenance(rec)
```

## Model Files

After training, the following files are generated:

```
models/
├── forecast_sensor.h5                  # Sensor forecasting model
├── forecast_sensor_config.json         # Model configuration
├── forecast_scaler_sensor.pkl          # Feature scaler
├── forecast_equipment.h5               # Equipment forecasting model
├── forecast_equipment_config.json
├── forecast_scaler_equipment.pkl
├── forecast_system.h5                  # System forecasting model
├── forecast_system_config.json
└── forecast_scaler_system.pkl

Metrics:
├── forecast_sensor_metrics.json        # Performance metrics
├── forecast_equipment_metrics.json
└── forecast_system_metrics.json
```

## Performance Metrics

Models are evaluated using:
- **Accuracy** - Overall prediction correctness
- **Precision** - How many predicted failures are actual failures
- **Recall** - How many actual failures are detected
- **F1 Score** - Harmonic mean of precision and recall

Example metrics:
```json
{
  "accuracy": 0.9234,
  "precision": 0.8876,
  "recall": 0.9012,
  "f1_score": 0.8943
}
```

## Data Requirements

### Minimum Data
- At least **48 consecutive readings** (4 hours) for prediction
- Data should include all required features for the model type

### Feature Requirements

**Sensor Model:**
- sensor_temp
- sensor_pressure
- sensor_humidity

**Equipment Model:**
- All sensor features
- runtime_hours
- load_factor

**System Model:**
- All equipment features
- zone_temp_avg
- zone_humidity_avg

## Troubleshooting

### Issue: "Not enough data"
**Solution:** Ensure you have at least 24 consecutive rows of sensor data

### Issue: "Model not found"
**Solution:** Run `python train_forecasting.py` first to train the models

### Issue: "Feature missing"
**Solution:** Verify your CSV contains all required features for the model type

### Issue: Low prediction accuracy
**Solution:** 
- Increase SEQUENCE_LENGTH to capture more history
- Train with more EPOCHS
- Use a larger dataset
- Try different model architectures

## Integration with Existing System

The forecasting system works alongside existing models:

1. **Current Models** (train.py) - Binary classification for current state
2. **Forecasting Models** (train_forecasting.py) - Time series prediction for future states

Both can be used together for comprehensive monitoring:
- Use current models for immediate failure detection
- Use forecasting models for preventive maintenance scheduling

## Next Steps

1. **Train Models**: Run `python train_forecasting.py`
2. **Test Predictions**: Run `python predict_maintenance.py`
3. **Review Metrics**: Check `forecast_*_metrics.json` files
4. **Integrate**: Add to your Flask app or monitoring system
5. **Schedule**: Set up automated predictions on new data

## Benefits

✅ **Proactive Maintenance** - Fix issues before they cause downtime  
✅ **Cost Savings** - Reduce emergency repairs and equipment damage  
✅ **Improved Reliability** - Maintain optimal HVAC performance  
✅ **Data-Driven Decisions** - Schedule maintenance based on predictions  
✅ **Resource Optimization** - Allocate technicians efficiently

## Support

For questions or issues:
1. Check model metrics in JSON files
2. Review training logs for errors
3. Verify data format matches requirements
4. Adjust hyperparameters for your specific use case
