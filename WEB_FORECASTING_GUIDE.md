# HVAC Forecasting Web Interface - User Guide

## Overview

The HVAC system now includes a **web-based forecasting interface** where users can upload CSV files and get future failure predictions with maintenance recommendations.

## Accessing the Forecasting Interface

1. **Start the Flask application:**
   ```bash
   python app.py
   ```

2. **Open your browser and navigate to:**
   ```
   http://localhost:5000
   ```

3. **Click on "Predictive Forecasting"** from the home page

## How to Use

### Step 1: Select Forecasting Model

Choose from three available models:

- **System-Level Forecasting** (Recommended)
  - Predicts overall HVAC system failures
  - Requires: sensor_temp, sensor_pressure, sensor_humidity, runtime_hours, load_factor, zone_temp_avg, zone_humidity_avg
  
- **Equipment-Level Forecasting**
  - Predicts equipment component failures
  - Requires: sensor_temp, sensor_pressure, sensor_humidity, runtime_hours, load_factor

- **Sensor-Level Forecasting**
  - Predicts individual sensor failures
  - Requires: sensor_temp, sensor_pressure, sensor_humidity

### Step 2: Upload CSV File

- **Click to upload** or **drag and drop** your CSV file
- File must contain **at least 48 consecutive rows** of sensor data (4 hours)
- Data should be in chronological order
- Use 5-minute intervals between readings

#### CSV Format Example:

```csv
timestamp,sensor_temp,sensor_pressure,sensor_humidity,runtime_hours,load_factor,zone_temp_avg,zone_humidity_avg
2025-11-01 00:00:00,26.49,0.99,50.85,496,0.85,27.13,48.00
2025-11-01 00:00:05,24.59,1.02,49.39,118,0.89,24.60,47.51
...
```

### Step 3: View Results

After uploading, you'll see:

1. **Summary Cards**
   - Data points analyzed
   - Forecast horizon
   - Number of predictions
   - Analysis time

2. **Maintenance Recommendations**
   - Urgency level (CRITICAL, HIGH, MEDIUM, LOW, MONITORING, HEALTHY)
   - Component affected
   - Time to failure (in hours)
   - Failure probability (%)
   - Recommended action
   - Detailed explanation

3. **Failure Probability Chart**
   - Visual graph showing probability trends over the forecast horizon
   - Interactive tooltips with exact values

4. **Detailed Timeline Table**
   - Step-by-step predictions for each time interval
   - Color-coded probability bars

## Understanding Results

### Urgency Levels

| Urgency | Color | Time to Failure | Action |
|---------|-------|----------------|--------|
| 🔴 **CRITICAL** | Red | < 1 hour | Immediate maintenance required |
| 🟠 **HIGH** | Orange | 1-2 hours | Schedule within 1 hour |
| 🟡 **MEDIUM** | Yellow | 2-4 hours | Schedule within 4 hours |
| ⚪ **LOW** | Gray | > 4 hours | Plan preventive maintenance |
| 🔵 **MONITORING** | Blue | No failure | Elevated risk, monitor closely |
| 🟢 **HEALTHY** | Green | No issues | System operating normally |

### Example Result

```
MAINTENANCE RECOMMENDATIONS:

🔴 CRITICAL
HVAC System

⏱ Time to Failure: 0.75 hours
📊 Probability: 87.3%
✅ Immediate maintenance required
🔧 Full system diagnostic required. Check all subsystems.
```

## Features

✅ **Three Forecasting Models** - Choose based on your needs  
✅ **Drag & Drop Upload** - Easy file upload interface  
✅ **Visual Charts** - See probability trends over time  
✅ **Detailed Timeline** - Step-by-step predictions  
✅ **Color-Coded Urgency** - Quickly identify critical issues  
✅ **Printable Reports** - Generate maintenance reports  
✅ **Responsive Design** - Works on desktop and mobile

## Before First Use

**Train the forecasting models:**

```bash
python train_forecasting.py
```

This will create the required model files in the `models/` directory:
- `forecast_sensor.h5`
- `forecast_equipment.h5`
- `forecast_system.h5`

And their corresponding scalers and configurations.

## Troubleshooting

### "No forecasting models found"

**Solution:** Run `python train_forecasting.py` to train the models first.

### "Missing required columns"

**Solution:** Ensure your CSV has all required columns for the selected model type.

### "Need at least 24 rows"

**Solution:** Upload a CSV with minimum 24 consecutive rows of data.

### Chart not displaying

**Solution:** Make sure JavaScript is enabled in your browser.

## Tips for Best Results

1. **Use Recent Data**: Upload your most recent sensor readings for accurate predictions
2. **Complete Data**: Ensure all required columns have values (no missing data)
3. **Chronological Order**: Data should be sorted by timestamp
4. **Regular Intervals**: Maintain 5-minute intervals between readings
5. **Check All Models**: Try different model types for comprehensive analysis

## Integration

The forecasting interface is fully integrated with the existing HVAC prediction system:

- **Home Page** → Access all features
- **Single Prediction** → Manual input for immediate analysis
- **Batch Processing** → Process multiple records
- **Forecasting** → Predict future failures ← **NEW!**

## API Endpoints

For programmatic access:

```
GET  /forecast              - Show upload page
POST /forecast_predict      - Submit CSV for prediction
```

## Next Steps

1. ✅ Train forecasting models
2. ✅ Upload historical data
3. ✅ Review predictions
4. ✅ Schedule maintenance based on recommendations
5. ✅ Monitor system regularly

## Support

For detailed forecasting documentation, see:
- [FORECASTING_GUIDE.md](FORECASTING_GUIDE.md)
- [QUICK_START_FORECASTING.md](QUICK_START_FORECASTING.md)
- [FORECASTING_SUMMARY.md](FORECASTING_SUMMARY.md)

---

**Ready to use?** Start the app with `python app.py` and navigate to the forecasting page! 🚀
