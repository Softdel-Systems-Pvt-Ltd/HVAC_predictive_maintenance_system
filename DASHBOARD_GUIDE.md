# HVAC Dashboard Guide

## Overview
The HVAC Predictive Maintenance Dashboard provides real-time monitoring and comprehensive analytics for your HVAC system with AI-powered insights.

## Features

### 1. **Real-Time Status Cards**
- **System Status**: Overall system health (NORMAL, WARNING, CRITICAL)
- **Failure Risk**: Current failure probability percentage with risk level
- **Anomalies Detected**: Count and percentage of anomalous readings
- **Remaining Useful Life (RUL)**: Estimated hours until potential failure

### 2. **Interactive Charts**
- **24-Hour Failure Probability Trend**: Visual timeline showing how failure risk evolves
- **Multi-Horizon Risk Forecast**: Bar chart showing risk at 1h, 3h, 6h, 12h, and 24h intervals
- **Anomaly Score Distribution**: Doughnut chart showing normal vs. anomalous readings

### 3. **AI Model Status**
- Live indicators showing which models are loaded and active:
  - Anomaly Detector
  - LSTM Predictor
  - Data Scaler

### 4. **Active Alerts & Recommendations**
Color-coded alerts with urgency levels:
- 🚨 **CRITICAL** (Red): Immediate action required
- ⚠️ **HIGH** (Orange): Schedule maintenance soon
- ⚡ **MEDIUM** (Yellow): Plan preventive maintenance
- ✓ **LOW** (Green): Continue monitoring

Each alert includes:
- Alert type and urgency
- Detailed message
- Recommended action
- Timeline for action
- Components to check

### 5. **System Components Health**
Individual health status for:
- Compressor
- Evaporator
- Condenser
- Fan Motors
- Temperature Sensors
- Humidity Sensors

Each component shows:
- Health percentage
- Status (OPERATIONAL, DEGRADED, FAILURE)
- Color-coded indicators

### 6. **Recent Activity**
Track recent data uploads and analyses with:
- File names
- File sizes
- Upload timestamps

## How to Use

### Access the Dashboard

1. **Start the Flask Application**:
   ```bash
   python app_new.py
   ```

2. **Navigate to Dashboard**:
   - Open browser to: `http://localhost:5001/dashboard`
   - Or click "📊 Dashboard" from the home page

### Analyze Data

1. **Upload Data First**:
   - Use the "📤 Upload Data" button or go to `/upload`
   - Upload your HVAC sensor CSV file
   - Wait for analysis to complete

2. **View Results on Dashboard**:
   - Click "🔍 Analyze Latest Data" button on the dashboard
   - The dashboard will automatically update with:
     - Current failure risk
     - Anomaly detection results
     - Multi-horizon predictions
     - Component health status
     - Actionable recommendations

3. **Auto-Refresh**:
   - Dashboard auto-refreshes every 30 seconds
   - Manual refresh: Click "🔄 Refresh" button

### Interpreting Results

#### Failure Risk Levels
- **0-20%**: MINIMAL - System operating normally
- **20-40%**: LOW - Continue monitoring
- **40-60%**: MEDIUM - Plan preventive maintenance
- **60-80%**: HIGH - Schedule maintenance soon
- **80-100%**: CRITICAL - Immediate action required

#### Anomaly Detection
- **0-1%**: Normal background noise
- **1-5%**: Minor anomalies, monitor trends
- **5-10%**: Moderate concern, investigate
- **>10%**: High anomaly rate, immediate attention

#### Component Health
- **95-100%**: OPERATIONAL (Green)
- **75-94%**: DEGRADED (Orange) 
- **<75%**: FAILURE RISK (Red)

## Dashboard Sections

### Status Overview
Quick glance at the 4 most important metrics:
- System Status
- Failure Risk
- Anomaly Count
- Remaining Useful Life

### Failure Probability Trend
Shows predicted failure probability over the next 24 hours. Rising trend indicates increasing risk.

### Multi-Horizon Forecast
Compare failure risk at different time horizons:
- **1 hour**: Immediate risk
- **3 hours**: Short-term risk
- **6 hours**: Medium-term risk
- **12 hours**: Half-day forecast
- **24 hours**: Full-day forecast

### Alerts & Recommendations
Prioritized list of actions to take:
1. **Critical alerts** at the top (red)
2. **High priority** (orange)
3. **Medium priority** (yellow)
4. **Low priority** (green)

Each alert provides:
- What the issue is
- Why it matters
- What to do about it
- When to do it
- Which components to check

### Component Health Grid
Visual health status for each major system component. Click or hover for more details.

### Recent Activity
History of recent data uploads and analyses for tracking and auditing.

## API Endpoints

The dashboard uses these API endpoints:

### GET `/api/dashboard/stats`
Returns:
- System status
- Model loading status
- Recent file uploads
- Total analyses count

### POST `/api/dashboard/analyze`
Analyzes the most recent uploaded data file and returns:
- Anomaly detection results
- Failure predictions
- Multi-horizon forecasts
- Remaining useful life
- Recommendations

## Data Requirements

For best results, upload CSV files with:
- Timestamp column
- Temperature readings (Supply, Return, Outdoor)
- Humidity readings (Supply, Return, Outdoor)
- Energy and Power consumption
- At least 10 data points (sequences)

## Troubleshooting

### "No data available" Error
**Solution**: Upload data via `/upload` endpoint first

### Models Not Loaded
**Solution**: Run training scripts to generate models:
```bash
python train.py
python train_pipeline.py
```

### Charts Not Updating
**Solution**: 
1. Click "🔍 Analyze Latest Data" button
2. Verify data was uploaded successfully
3. Check browser console for errors

### Incorrect Predictions
**Solution**:
- Ensure uploaded data matches training data format
- Verify CSV has required columns
- Check data quality (no missing values)

## Best Practices

1. **Regular Uploads**: Upload data regularly for trend analysis
2. **Monitor Trends**: Watch for gradual increases in failure risk
3. **Act on Alerts**: Follow recommendations based on urgency
4. **Track RUL**: Plan maintenance before RUL drops below 12 hours
5. **Component Health**: Address degraded components proactively

## Navigation

- **🏠 Home**: Return to main page
- **📤 Upload Data**: Upload new sensor data
- **🔄 Refresh**: Manually refresh dashboard
- **📊 Dashboard**: Current page

## Support

For issues or questions:
1. Check this guide
2. Review `QUICK_START.md` for setup
3. Check `TESTING_GUIDE.md` for data format
4. Review application logs in terminal

## Update Frequency

- **Status Cards**: Real-time when analyzed
- **Charts**: Updated after each analysis
- **Alerts**: Generated with each prediction
- **Activity Log**: Updates with each upload
- **Auto-Refresh**: Every 30 seconds

---

**Last Updated**: March 2026  
**Version**: 2.0  
**Dashboard Route**: `/dashboard`
