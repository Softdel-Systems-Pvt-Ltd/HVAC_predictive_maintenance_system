# 🧪 HVAC Predictive Maintenance System - Testing Guide

Complete guide to test and validate your predictive maintenance system.

---

## 📋 Testing Checklist

### Pre-Testing Setup
- [ ] Python 3.8+ installed
- [ ] All dependencies installed
- [ ] Directory structure created
- [ ] Dataset file accessible
- [ ] Config.yaml updated

---

## 🚀 Quick Test (5 Minutes)

### Test 1: Verify Installation

```powershell
# Test Python and key packages
python -c "import pandas, numpy, sklearn, tensorflow, flask, yaml; print('✅ All packages installed')"
```

**Expected Output:** `✅ All packages installed`

---

### Test 2: Run Initialization Script

```powershell
python initialize_system.py
```

**Expected Output:**
- ✅ Python version check passes
- ✅ Directories created
- ✅ Dependencies verified
- ✅ Dataset found (if path is correct)

---

### Test 3: Test Data Processor

```powershell
# Create test script
python -c "
from src.data_processor import HVACDataProcessor
import pandas as pd
import numpy as np

# Create sample data
dates = pd.date_range('2024-01-01', periods=100, freq='15min')
data = {
    'timestamp': dates,
    'return_temp': np.random.uniform(20, 25, 100),
    'supply_temp': np.random.uniform(15, 20, 100),
    'outdoor_temp': np.random.uniform(5, 15, 100),
    'return_humidity': np.random.uniform(40, 60, 100),
    'supply_humidity': np.random.uniform(60, 80, 100),
    'outdoor_humidity': np.random.uniform(70, 90, 100),
    'setpoint_temp': np.random.uniform(21, 23, 100),
    'saturation_temp': np.random.uniform(14, 17, 100),
    'fan_power': np.random.uniform(2, 3, 100),
    'fan_energy': np.random.uniform(0.5, 0.7, 100)
}
df = pd.DataFrame(data)

# Test processor
processor = HVACDataProcessor()
df_processed = processor.engineer_features(df)
print(f'✅ Data processor working! Created {len(df_processed.columns)} features from {len(df.columns)} columns')
"
```

**Expected Output:** `✅ Data processor working! Created [75+] features from 11 columns`

---

### Test 4: Test Anomaly Detector

```powershell
python -c "
from src.anomaly_detector import HVACAnomalyDetector
import numpy as np

# Create sample data
X_normal = np.random.randn(100, 10)

# Test detector
detector = HVACAnomalyDetector()
detector.initialize_detectors()
detector.fit(X_normal)
predictions, _ = detector.predict_ensemble(X_normal)

print(f'✅ Anomaly detector working! Processed {len(predictions)} samples')
print(f'   Detected {np.sum(predictions == -1)} anomalies')
"
```

**Expected Output:** 
```
✅ Anomaly detector working! Processed 100 samples
   Detected [5-15] anomalies
```

---

### Test 5: Test LSTM Predictor

```powershell
python -c "
from src.lstm_predictor import HVACLSTMPredictor
import numpy as np

# Create sample sequences
X = np.random.randn(50, 24, 10)  # 50 samples, 24 timesteps, 10 features
y = np.random.randint(0, 2, (50, 1))

# Test predictor
predictor = HVACLSTMPredictor()
model = predictor.build_lstm_model((24, 10), output_dim=1)

print('✅ LSTM predictor working! Model built successfully')
print(f'   Total parameters: {model.count_params():,}')
"
```

**Expected Output:**
```
✅ LSTM predictor working! Model built successfully
   Total parameters: [100,000+]
```

---

## 🎓 Full System Test (30-40 Minutes)

### Step 1: Prepare Test Data

Create a small test CSV file: `test_data.csv`

```powershell
# Create test data script
python -c "
import pandas as pd
import numpy as np

# Generate 200 rows (about 50 hours of data)
dates = pd.date_range('2024-01-01', periods=200, freq='15min')
np.random.seed(42)

data = {
    'timestamp': dates,
    'return_temp': 22 + np.random.randn(200) * 2 + np.sin(np.arange(200) * 0.1) * 3,
    'supply_temp': 18 + np.random.randn(200) * 1.5 + np.sin(np.arange(200) * 0.1) * 2,
    'outdoor_temp': 10 + np.random.randn(200) * 5 + np.sin(np.arange(200) * 0.05) * 8,
    'return_humidity': 45 + np.random.randn(200) * 5,
    'supply_humidity': 65 + np.random.randn(200) * 5,
    'outdoor_humidity': 80 + np.random.randn(200) * 10,
    'setpoint_temp': 22 + np.random.randn(200) * 0.5,
    'saturation_temp': 15 + np.random.randn(200) * 1,
    'fan_power': 2.3 + np.random.randn(200) * 0.3,
    'fan_energy': 0.58 + np.random.randn(200) * 0.05
}

df = pd.DataFrame(data)
df.to_csv('test_data.csv', index=False)
print('✅ Test data created: test_data.csv (200 rows)')
print(f'   Date range: {df.timestamp.min()} to {df.timestamp.max()}')
"
```

---

### Step 2: Test Data Processing Pipeline

```powershell
python -c "
from src.data_processor import HVACDataProcessor
import pandas as pd

# Load test data
df = pd.read_csv('test_data.csv')
print(f'📂 Loaded test data: {len(df)} rows')

# Process
processor = HVACDataProcessor()
df[processor.config['processing']['timestamp_col']] = pd.to_datetime(df['timestamp'])
df_processed = processor.engineer_features(df)
df_normalized, scaler = processor.normalize_data(df_processed)

print(f'✅ Processing complete!')
print(f'   Original features: 11')
print(f'   Engineered features: {len(df_processed.columns)}')
print(f'   Normalized features: {len(df_normalized.columns)}')
"
```

**Expected Output:**
```
📂 Loaded test data: 200 rows
✅ Processing complete!
   Original features: 11
   Engineered features: 75+
   Normalized features: 75+
```

---

### Step 3: Test Complete Training Pipeline

**Update config.yaml first:**
```yaml
data:
  raw_path: "test_data.csv"  # Point to test data
```

Then run:

```powershell
# Run full training (will take 15-20 minutes with test data)
python train_pipeline.py
```

**Expected Output:**
```
🚀 HVAC PREDICTIVE MAINTENANCE - COMPLETE TRAINING PIPELINE
============================================================

STEP 1: DATA PROCESSING
-----------------------
📂 Loading data from: test_data.csv
✅ Loaded 200 rows × 11 columns
🔧 Engineering features...
✅ Created 64+ new features

STEP 2: ANOMALY DETECTION TRAINING
-----------------------------------
🎯 Training anomaly detectors...
✅ Isolation Forest trained
✅ One-Class SVM trained
✅ Local Outlier Factor trained

STEP 3: CREATING FAILURE LABELS
--------------------------------
Failure samples: [20-40] (10-20%)
Normal samples: [160-180] (80-90%)

STEP 4: PREPARING SEQUENCES FOR LSTM
-------------------------------------
✅ Created [100+] sequences

STEP 5: SPLITTING DATA
----------------------
Training set: [80+] samples
Validation set: [16+] samples
Test set: [20+] samples

STEP 6: TRAINING LSTM MODEL
----------------------------
Epoch 1/100
[Training progress...]
✅ Training complete

STEP 7: MODEL EVALUATION
-------------------------
📊 Test Accuracy: 0.85-0.92
📊 Precision: 0.80-0.90
📊 Recall: 0.85-0.92

STEP 8: SAVING MODELS
----------------------
✅ All models saved

✅ TRAINING PIPELINE COMPLETE!
```

**Files Created:**
- `models/anomaly_detectors/*.pkl` (3 files)
- `models/predictive/hvac_lstm_model.h5`
- `models/scalers/data_scaler.pkl`
- `results/anomaly_analysis.csv`
- `results/training_results.json`
- `training_history.png`

---

### Step 4: Test Web Application

```powershell
# Start the web server
python app_new.py
```

**Expected Output:**
```
🚀 HVAC PREDICTIVE MAINTENANCE SYSTEM
======================================

🌐 Server running at: http://0.0.0.0:5000

📋 Available endpoints:
  • Home: http://localhost:5000/
  • Upload: http://localhost:5000/upload
  • Status: http://localhost:5000/status
```

**Manual Tests:**

1. **Test Status Endpoint:**
   - Open browser: `http://localhost:5000/status`
   - Should see JSON with models_loaded: true for all models

2. **Test Home Page:**
   - Open: `http://localhost:5000/`
   - Verify all status indicators show green/active
   - Check that all cards display correctly

3. **Test Upload Page:**
   - Click "Upload & Analyze"
   - Or go to: `http://localhost:5000/upload`
   - Drag and drop `test_data.csv`
   - Click "Analyze Data"
   - Wait 2-5 seconds

**Expected Results:**
```
📊 Analysis Results
-------------------

🔍 Anomaly Detection
Status: NORMAL or ALERT
Anomalies Detected: 10-30 (5-15%)
Average Score: 0.2-0.5

🎯 Failure Prediction
Status: NORMAL/WARNING/CRITICAL
Failure Probability: 20-80%
Time to Failure: 2-12 hours
Risk Level: LOW/MEDIUM/HIGH/CRITICAL

💡 Recommendations
[Actionable recommendations based on risk level]
```

---

## 🔬 Advanced Testing

### Test Individual Components

#### Test 1: Data Quality Check

```powershell
python -c "
from src.data_processor import HVACDataProcessor
import pandas as pd

df = pd.read_csv('test_data.csv')
processor = HVACDataProcessor()
df['timestamp'] = pd.to_datetime(df['timestamp'])
df_sorted = df.sort_values('timestamp').reset_index(drop=True)

quality = processor.check_data_quality(df_sorted)
print('📊 Data Quality Report:')
print(f'   Total rows: {quality[\"total_rows\"]}')
print(f'   Duplicates: {quality[\"duplicates\"]}')
print(f'   Time gaps: {quality[\"time_gaps\"]}')
print(f'   Duration: {quality[\"date_range\"][\"duration_days\"]} days')
"
```

#### Test 2: Anomaly Scores

```powershell
python -c "
from src.data_processor import HVACDataProcessor
from src.anomaly_detector import HVACAnomalyDetector
import pandas as pd
import numpy as np

# Load and process
df = pd.read_csv('test_data.csv')
processor = HVACDataProcessor()
df['timestamp'] = pd.to_datetime(df['timestamp'])

# Get features
feature_cols = [col for col in df.columns if col != 'timestamp']
X = df[feature_cols].values

# Load trained detector
detector = HVACAnomalyDetector()
detector.load_models()

# Get scores
scores = detector.get_anomaly_scores(X)
print('📊 Anomaly Scores:')
print(f'   Min: {np.min(scores[\"average\"]):.3f}')
print(f'   Max: {np.max(scores[\"average\"]):.3f}')
print(f'   Mean: {np.mean(scores[\"average\"]):.3f}')
print(f'   Std: {np.std(scores[\"average\"]):.3f}')
"
```

#### Test 3: LSTM Predictions

```powershell
python -c "
from src.data_processor import HVACDataProcessor
from src.lstm_predictor import HVACLSTMPredictor
import pandas as pd
import numpy as np

# Load data
df = pd.read_csv('test_data.csv')
df['timestamp'] = pd.to_datetime(df['timestamp'])

# Process
processor = HVACDataProcessor()
processor.load_scaler()
df_processed = processor.engineer_features(df)
feature_cols = [col for col in df_processed.columns if col != 'timestamp']

# Create sequence
sequence_length = 96
if len(df_processed) >= sequence_length:
    recent_data = df_processed[feature_cols].tail(sequence_length)
    X = processor.scaler.transform(recent_data.values)
    X = X.reshape(1, sequence_length, len(feature_cols))
    
    # Load model and predict
    predictor = HVACLSTMPredictor()
    predictor.load_model('models/predictive/hvac_lstm_model.h5')
    
    prediction = predictor.predict(X)
    print('🎯 LSTM Prediction:')
    print(f'   Failure Probability: {prediction[0][0]*100:.2f}%')
    print(f'   Risk Level: {\"HIGH\" if prediction[0][0] > 0.6 else \"MEDIUM\" if prediction[0][0] > 0.3 else \"LOW\"}')
else:
    print(f'⚠️ Need {sequence_length} rows, have {len(df_processed)}')
"
```

---

## 🧪 API Testing

### Test with cURL (Windows)

```powershell
# Test status endpoint
curl http://localhost:5000/status

# Test file upload
curl -X POST -F "file=@test_data.csv" http://localhost:5000/predict
```

### Test with Python Requests

```powershell
python -c "
import requests

# Test status
response = requests.get('http://localhost:5000/status')
print('Status:', response.status_code)
print(response.json())

# Test upload
with open('test_data.csv', 'rb') as f:
    files = {'file': f}
    response = requests.post('http://localhost:5000/predict', files=files)
    print('\nPrediction:', response.status_code)
    if response.ok:
        result = response.json()
        print(f\"Anomalies: {result.get('anomaly_detection', {}).get('total_anomalies', 'N/A')}\")
        print(f\"Failure Prob: {result.get('failure_prediction', {}).get('probability', 'N/A')}%\")
"
```

---

## ✅ Expected Test Results Summary

### ✅ **All Tests Pass If:**

1. **Installation Tests:**
   - All packages import successfully
   - Python version 3.8+
   - No import errors

2. **Component Tests:**
   - Data processor creates 75+ features
   - Anomaly detector trains and predicts
   - LSTM model builds without errors

3. **Training Tests:**
   - Pipeline completes in 15-30 minutes
   - Models saved to correct directories
   - Accuracy > 80%

4. **Web Application Tests:**
   - Server starts on port 5000
   - Status endpoint returns valid JSON
   - File upload works
   - Predictions returned in < 5 seconds
   - Results display correctly

5. **Prediction Tests:**
   - Anomaly scores between 0-1
   - Failure probability between 0-100%
   - Recommendations provided
   - No crashes or errors

---

## ❌ Troubleshooting Test Failures

### Test Fails: "Module not found"
```powershell
pip install --upgrade -r requirements_new.txt
```

### Test Fails: "File not found"
- Check file paths in config.yaml
- Use absolute paths
- Verify files exist

### Test Fails: "Insufficient data"
- Need minimum 96 rows for LSTM
- Test data has 200 rows
- Check sequence_length in config

### Test Fails: "Model not found"
- Run training first: `python train_pipeline.py`
- Check models/ directory exists
- Verify training completed

### Test Fails: Web app won't start
- Check port 5000 is available
- Try different port in config.yaml
- Check Flask is installed

### Test Fails: Predictions are all same
- Check data normalization
- Verify scaler was saved
- Retrain models

### Test Fails: Low accuracy
- Use more training data (> 1000 rows)
- Increase epochs in config.yaml
- Tune model architecture

---

## 📊 Performance Benchmarks

**On Test Data (200 rows):**
- Data Processing: < 5 seconds
- Feature Engineering: < 3 seconds
- Anomaly Detection: < 1 second
- Training Time: 15-20 minutes
- Prediction Time: 2-3 seconds

**On Full Dataset (10,000+ rows):**
- Data Processing: 1-2 minutes
- Feature Engineering: 30-60 seconds
- Training Time: 20-30 minutes
- Prediction Time: 2-3 seconds

---

## 🎯 Next Steps After Testing

Once all tests pass:

1. ✅ **Use Real Data**
   - Update config.yaml with actual HVAC dataset
   - Retrain models: `python train_pipeline.py`

2. ✅ **Fine-Tune**
   - Adjust thresholds in config.yaml
   - Tune model architecture
   - Validate on known failures

3. ✅ **Deploy**
   - Use production server (Gunicorn)
   - Set up monitoring
   - Configure backups

4. ✅ **Monitor**
   - Track prediction accuracy
   - Log all predictions
   - Retrain periodically

---

## 📝 Test Results Template

```
HVAC Predictive Maintenance - Test Results
Date: [DATE]
Tester: [NAME]

✅ Installation Tests
   [ ] Python version check
   [ ] Dependencies installed
   [ ] Directories created

✅ Component Tests
   [ ] Data processor
   [ ] Anomaly detector
   [ ] LSTM predictor

✅ Integration Tests
   [ ] Full training pipeline
   [ ] Model saving/loading
   [ ] Results generation

✅ Web Application Tests
   [ ] Server starts
   [ ] Status endpoint
   [ ] File upload
   [ ] Predictions

✅ Performance Tests
   [ ] Processing speed
   [ ] Prediction speed
   [ ] Accuracy metrics

Notes:
[Any issues or observations]

Overall Status: PASS / FAIL
```

---

**Ready to test? Start with the Quick Test section! 🚀**
