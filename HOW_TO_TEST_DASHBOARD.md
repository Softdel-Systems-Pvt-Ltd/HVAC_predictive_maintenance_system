# 🧪 How to Test the HVAC Dashboard

## Step 1: Start the Server

Open PowerShell in the project folder and run:

```powershell
python app_new.py
```

Wait until you see:
```
✅ All available models loaded successfully
🌐 Server running at: http://0.0.0.0:5000
```

---

## Step 2: Open Dashboard in Browser

Open your web browser (Chrome, Edge, Firefox) and go to:

```
http://localhost:5000/dashboard
```

---

## Step 3: Analyze Data

On the dashboard page:

1. **Click the "🔍 Analyze Latest Data" button**
   - This analyzes the most recent uploaded test data

2. **Wait 5-10 seconds** for processing

---

## Step 4: Verify the Charts Appear

You should see these 4 charts populate with data:

### ✅ Chart 1: Failure Probability Trend (24-Hour Forecast)
- **Type**: Line chart
- **Data**: 24 points showing probability increasing over 6 hours
- **X-axis**: Time (0h to 6h)
- **Y-axis**: Failure Probability (0% to 100%)

### ✅ Chart 2: Multi-Horizon Risk Forecast  
- **Type**: Bar chart
- **Data**: 5 bars (1h, 3h, 6h, 12h, 24h forecasts)
- **Shows**: How risk increases at different time horizons

### ✅ Chart 3: Anomaly Score Distribution
- **Type**: Pie/Donut chart
- **Shows**: Percentage of normal vs anomalous readings

### ✅ Chart 4: System Components Health
- **Type**: Grid of health cards
- **Shows**: Status of Compressor, Evaporator, Condenser, etc.

---

## Step 5: Check Dashboard Statistics

At the top of the page, verify these cards update:

- **System Status**: Should show CRITICAL, WARNING, or NORMAL
- **Failure Risk**: Shows current probability % with color coding
- **Anomaly Count**: Number of detected anomalies
- **Remaining Useful Life**: Estimated hours until maintenance needed

---

## Step 6: Review Alerts

Scroll down to the **"Active Alerts & Recommendations"** section:

- Should show alerts with urgency levels (CRITICAL, HIGH, MEDIUM, LOW)
- Each alert includes:
  - Message describing the issue
  - Recommended action
  - Timeline for action
  - Components to check

---

## 🔍 Alternative Testing Methods

### Test API Directly

Run this command in a new PowerShell window:

```powershell
python test_dashboard_detailed.py
```

You'll see the raw JSON data structure being returned.

### Simple Test Page

Go to: `http://localhost:5000/test-chart`

This shows a single chart with raw data output for debugging.

---

## 🐛 Troubleshooting

### Charts not showing?
1. Open browser Developer Tools (F12)
2. Go to Console tab
3. Look for error messages
4. Verify you see: `✅ Failure trend chart updated with 24 data points`

### No data appearing?
1. Make sure test_data.csv exists in the project folder
2. Upload data via: `http://localhost:5000/upload`
3. Then return to dashboard and click "Analyze Latest Data"

### Server won't start?
1. Check if port 5000 is already in use
2. Try: `python app_new.py` again
3. Look for error messages in the terminal

---

## ✅ Expected Results

When working correctly, you should see:

- ✅ All 4 charts displaying data
- ✅ Status cards showing current metrics
- ✅ Alerts section with recommendations
- ✅ Recent activity showing uploaded files
- ✅ All indicators showing proper color coding (green/yellow/red)

The **Failure Probability Trend** chart specifically should show:
- Starting probability: ~56%
- Ending probability: ~82%
- Smooth ascending line over 6 hours
- 24 data points (15-minute intervals)

---

## 📊 Sample Test Output

When you click "Analyze Latest Data", the dashboard should update within 5-10 seconds showing:

**Status Cards:**
- System Status: WARNING (yellow)
- Failure Risk: 56.59% (yellow)
- Anomalies: 100 (red)
- RUL: 1.7 hours (red)

**Charts:**
- Failure trend: Line going from 56% to 82%
- Horizon forecast: 5 bars with increasing heights
- Anomaly distribution: Mostly red (100% anomalous)
- Component health: 6 components with status indicators

**Alerts:**
- CRITICAL: High failure risk detected
- HIGH: 100 anomalous readings detected
- HIGH: Multiple horizon warnings

---

That's it! The dashboard is fully functional and ready to use.
