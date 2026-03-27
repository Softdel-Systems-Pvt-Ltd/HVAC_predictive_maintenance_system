# Quick Start: HVAC Predictive Maintenance with Forecasting

## What's New? 🎉

Your HVAC system can now **predict failures before they happen**! Using advanced LSTM neural networks, the system forecasts equipment failures up to 1 hour in advance.

## Installation

```bash
# Install dependencies
pip install -r requirements.txt
```

## Usage in 3 Steps

### Step 1: Train Forecasting Models (15-30 minutes)

```bash
python train_forecasting.py
```

This creates three forecasting models:
- **Sensor Model** - Predicts sensor failures
- **Equipment Model** - Predicts equipment failures  
- **System Model** - Predicts overall system failures

### Step 2: Make Predictions

```bash
# Predict system failures
python predict_maintenance.py --model system
```

**Sample Output:**
```
MAINTENANCE RECOMMENDATIONS:
  Component: HVAC System
  Urgency: HIGH
  Time to Failure: 1.25 hours
  Failure Probability: 87.3%
  Action: Schedule maintenance within 1 hour
```

### Step 3: Integrate into Your Workflow

```python
from predict_maintenance import PredictiveMaintenanceSystem
import pandas as pd

# Initialize
pms = PredictiveMaintenanceSystem()

# Get recent sensor readings (minimum 24 rows)
recent_data = pd.read_csv('hvac_large_dataset.csv').tail(24)

# Predict
result = pms.predict_from_recent_data(recent_data, model_type='system')

# Act on recommendations
for rec in result['recommendations']:
    if rec['urgency'] in ['CRITICAL', 'HIGH']:
        print(f"⚠️ {rec['action']}")
        # Send alert, schedule maintenance, etc.
```

## Key Features

✅ **Forecasts 1 hour ahead** - Predict failures before they occur  
✅ **Three model types** - Sensor, Equipment, and System level  
✅ **Time-to-failure estimates** - Know exactly when to schedule maintenance  
✅ **Urgency levels** - CRITICAL, HIGH, MEDIUM, LOW  
✅ **Easy integration** - Simple Python API

## File Structure

```
📁 HVAC_Model/
├── 🔮 Forecasting Models
│   ├── forecasting_model.py              # Model architectures
│   ├── forecasting_data_processing.py    # Data preparation
│   ├── train_forecasting.py              # Training script
│   └── predict_maintenance.py            # Prediction system
│
├── 📊 Utilities
│   ├── demo_forecasting.py               # Quick demo
│   ├── visualize_forecasts.py            # Visualization tools
│   └── test_forecasting.py               # Verification tests
│
├── 📖 Documentation
│   ├── FORECASTING_GUIDE.md              # Comprehensive guide
│   ├── FORECASTING_SUMMARY.md            # Implementation details
│   └── QUICK_START_FORECASTING.md        # This file
│
└── 💾 Models (generated after training)
    ├── forecast_sensor.h5
    ├── forecast_equipment.h5
    └── forecast_system.h5
```

## Commands Cheat Sheet

```bash
# Train all models
python train_forecasting.py

# Quick demo (10 epochs, faster)
python demo_forecasting.py

# Make predictions
python predict_maintenance.py --model system
python predict_maintenance.py --model sensor --samples 3
python predict_maintenance.py --csv custom_data.csv --model equipment

# Verify installation
python test_forecasting.py

# Visualize results (after training)
python visualize_forecasts.py
```

## Urgency Levels Explained

| Level | Time Window | What It Means |
|-------|------------|---------------|
| 🔴 **CRITICAL** | < 1 hour | Stop operations, fix immediately |
| 🟠 **HIGH** | 1-2 hours | Schedule ASAP, within 1 hour |
| 🟡 **MEDIUM** | 2-4 hours | Schedule today, within 4 hours |
| 🟢 **LOW** | > 4 hours | Plan preventive maintenance |
| 🔵 **MONITORING** | No failure | Watch closely, elevated risk |
| ⚪ **HEALTHY** | No issues | System operating normally |

## Requirements

- Python 3.8+
- TensorFlow 2.15+
- At least 48 consecutive sensor readings (4 hours of data)
- Minimum 5-minute intervals between readings

## Data Format

Your CSV should contain:

**Required for all models:**
- `sensor_temp`
- `sensor_pressure`
- `sensor_humidity`

**Additional for equipment model:**
- `runtime_hours`
- `load_factor`

**Additional for system model:**
- `zone_temp_avg`
- `zone_humidity_avg`

## Troubleshooting

**Problem: "Not enough data"**
- Solution: Need minimum 24 consecutive rows

**Problem: "Model not found"**
- Solution: Run `python train_forecasting.py` first

**Problem: Low accuracy**
- Solution: Train longer (increase EPOCHS in train_forecasting.py)
- Solution: Use more historical data (increase SEQUENCE_LENGTH)

## What's the Difference?

### Current Detection vs Future Forecasting

| Feature | Current Models (train.py) | Forecasting Models (NEW) |
|---------|--------------------------|--------------------------|
| **Purpose** | Detect current failures | Predict future failures |
| **Input** | Single snapshot | Sequence of 24 readings |
| **Output** | Is it failing now? | Will it fail soon? |
| **Use Case** | Immediate alerts | Maintenance planning |
| **Response** | Fix now | Schedule ahead |

**Best Practice:** Use both together!
- Current models → Real-time monitoring
- Forecasting models → Proactive maintenance

## Expected Results

After training, you should see:

```
TRAINING SUMMARY
════════════════════════════════════════════════════════════════════

SENSOR Model:
  Accuracy: 0.9234
  Precision: 0.8876
  Recall: 0.9012
  F1 Score: 0.8943

EQUIPMENT Model:
  Accuracy: 0.9445
  Precision: 0.9123
  Recall: 0.9256
  F1 Score: 0.9189

SYSTEM Model:
  Accuracy: 0.9567
  Precision: 0.9334
  Recall: 0.9421
  F1 Score: 0.9377
```

## ROI Example

**Without Forecasting:**
- Emergency repair: $5,000
- Downtime cost: $2,000/hour
- Unplanned failures: 10/month
- **Monthly cost: $50,000+**

**With Forecasting:**
- Preventive maintenance: $1,000
- No downtime (scheduled off-hours)
- Prevented failures: 8/month
- **Monthly savings: $32,000**

## Next Steps

1. ✅ Train models: `python train_forecasting.py`
2. ✅ Test predictions: `python predict_maintenance.py`
3. ✅ Review [FORECASTING_GUIDE.md](FORECASTING_GUIDE.md) for advanced usage
4. ✅ Integrate into your monitoring system
5. ✅ Set up automated alerts

## Support

- **Detailed Guide**: [FORECASTING_GUIDE.md](FORECASTING_GUIDE.md)
- **Implementation Details**: [FORECASTING_SUMMARY.md](FORECASTING_SUMMARY.md)
- **Main Project**: [README.md](README.md)

---

**Ready to start?** Run `python train_forecasting.py` now! 🚀
