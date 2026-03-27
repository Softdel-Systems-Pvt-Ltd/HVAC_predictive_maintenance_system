# HVAC Predictive Maintenance - Quick Start Guide

## ⚡ 5-Minute Setup

### Step 1: Verify Python Installation
```powershell
python --version
# Should be 3.8 or higher
```

### Step 2: Install Dependencies
```powershell
cd "c:\Users\suchitra.khoje\Downloads\HVAC 3"
pip install -r requirements_new.txt
```

### Step 3: Update Configuration
Edit `config.yaml` - ensure the data path is correct:
```yaml
data:
  raw_path: "c:\\Users\\suchitra.khoje\\Downloads\\HVAC_NE_EC_19-21.csv"
```

### Step 4: Train Models
```powershell
python train_pipeline.py
```

**Wait 20-30 minutes** for training to complete.

### Step 5: Launch Web App
```powershell
python app_new.py
```

Visit: **http://localhost:5000**

---

## 🎯 What You Get

### After Training:
✅ Multi-algorithm anomaly detector  
✅ LSTM failure prediction model  
✅ Data preprocessing pipeline  
✅ Feature engineering (75+ features)  
✅ Web interface for predictions  

### Files Created:
```
models/
  ├── anomaly_detectors/
  │   ├── isolation_forest.pkl
  │   ├── one_class_svm.pkl
  │   └── local_outlier_factor.pkl
  ├── predictive/
  │   ├── hvac_lstm_model.h5
  │   └── hvac_lstm_model_config.json
  └── scalers/
      └── data_scaler.pkl

data/processed/
  └── hvac_processed.csv

results/
  ├── anomaly_analysis.csv
  ├── training_results.json
  └── training_history.png
```

---

## 📊 Data Requirements

### CSV Format
```csv
timestamp,return_temp,supply_temp,outdoor_temp,return_humidity,supply_humidity,outdoor_humidity,setpoint_temp,saturation_temp,fan_power,fan_energy
2019-11-01 00:00:00,22.5,18.3,10.2,45.5,65.2,85.0,22.0,15.5,2.3,0.58
2019-11-01 00:15:00,22.4,18.2,10.1,45.3,65.0,84.8,22.0,15.4,2.3,0.58
```

### Requirements:
- **Minimum rows:** 96 (24 hours of data)
- **Frequency:** 15 minutes
- **Required column:** `timestamp`
- **Numeric columns:** At least 5 sensor readings

---

## 🔄 Typical Workflow

### 1. Data Collection
Collect HVAC sensor data over time (minimum 24 hours).

### 2. Training (One-time)
```powershell
python train_pipeline.py
```

### 3. Deployment
```powershell
python app_new.py
```

### 4. Prediction (Ongoing)
Upload new data via web interface to get:
- Anomaly detection results
- Failure probability
- Time-to-failure estimate
- Maintenance recommendations

---

## 🎨 Web Interface Guide

### Home Page
- Shows system status
- Displays available features
- Links to upload page

### Upload Page
1. **Drag & drop** CSV file or click to browse
2. File is **validated** automatically
3. Click "**Analyze Data**"
4. View results in **3-5 seconds**

### Results Dashboard
- **Anomaly Detection:** Status, count, severity
- **Failure Prediction:** Probability, time estimate
- **Recommendations:** Actionable maintenance steps

---

## 🔧 Customization

### Adjust Model Architecture
Edit `config.yaml`:
```yaml
lstm_model:
  architecture: "lstm"  # Change to "gru" or "cnn_lstm"
  layers:
    - units: 128        # Increase for more capacity
      dropout: 0.3
```

### Adjust Training Parameters
```yaml
training:
  epochs: 100           # More epochs = better fit (but slower)
  batch_size: 32        # Smaller = more updates, slower training
```

### Adjust Alert Thresholds
```yaml
alerts:
  critical: 0.8         # >80% probability = critical
  high: 0.6             # 60-80% = high risk
  medium: 0.4           # 40-60% = medium risk
```

---

## ⚠️ Troubleshooting

### Error: "Module not found"
```powershell
pip install --upgrade -r requirements_new.txt
```

### Error: "File not found" during training
- Check `config.yaml` data path
- Ensure CSV file exists
- Use full absolute path

### Error: "Insufficient data"
- Need minimum 96 rows (24 hours)
- Check CSV has `timestamp` column
- Verify data format

### Warning: "Models not loaded"
- Run `python train_pipeline.py` first
- Check `models/` directory exists
- Verify training completed successfully

### Memory Error
- Reduce `batch_size` in config.yaml
- Reduce `sequence_length`
- Close other applications

---

## 📞 Need Help?

### Check These First:
1. Review `README_NEW.md` for detailed documentation
2. Run `python train_pipeline.py` to see detailed logs
3. Check `results/` folder for training outputs
4. Verify all files in `models/` directory exist

### Still Having Issues?
- Review training logs carefully
- Check Python version (3.8+)
- Verify TensorFlow installation
- Try CPU-only version if GPU errors

---

## 🚀 Advanced Usage

### Retrain Models
```powershell
# Delete old models
Remove-Item -Recurse models/*

# Train from scratch
python train_pipeline.py
```

### Export Predictions
Modify `app_new.py` to save predictions to database or file.

### Integrate with IoT
Connect real-time sensor streams to the `/predict` API endpoint.

### Deploy to Production
```powershell
# Install production server
pip install gunicorn

# Run with gunicorn
gunicorn -w 4 -b 0.0.0.0:5000 app_new:app
```

---

## ✅ Success Checklist

Before considering setup complete:

- [ ] Python 3.8+ installed
- [ ] All dependencies installed
- [ ] `config.yaml` updated with correct paths
- [ ] Training completed successfully
- [ ] Models exist in `models/` directory
- [ ] Web app starts without errors
- [ ] Can upload test CSV and get results
- [ ] Results show anomaly detection output
- [ ] Results show failure predictions

---

**You're all set! 🎉**

Start uploading your HVAC data and get intelligent maintenance recommendations!
