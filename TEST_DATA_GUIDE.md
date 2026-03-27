# Test Data Guide for Predictive Maintenance

## Available Test Files

### 1. **test_data.csv** - Normal Operations
- **Path:** `c:\Users\suchitra.khoje\Downloads\HVAC 3\test_data.csv`
- **Description:** Normal HVAC operation data
- **Expected Result:** Low anomaly scores, minimal maintenance alerts
- **Use Case:** Verify system handles normal conditions correctly

### 2. **test_data_faulty.csv** - Faulty Equipment (NEW!)
- **Path:** `c:\Users\suchitra.khoje\Downloads\HVAC 3\test_data_faulty.csv`
- **Description:** Contains multiple failure scenarios
- **Expected Result:** HIGH anomaly scores, CRITICAL maintenance alerts
- **Use Case:** Demonstrate predictive maintenance recommendations

## Fault Scenarios in test_data_faulty.csv

### 🔴 **Critical Issues (Rows 3-6, 8-10, 15-16, 22-23):**
- **Overheating:** T_Supply 28-46°C (normal: 17-20°C)
- **High Return Temps:** T_Return 31-50°C (normal: 22-24°C)
- **Humidity Spike:** RH_Supply 85-99% (normal: 60-65%)
- **Power Surge:** Power 4.8-14.2 kW (normal: 2.0-2.5 kW)
- **Energy Waste:** Energy 0.95-2.45 kWh (normal: 0.55-0.60 kWh)

**Expected Recommendations:**
- ⚠️ **Compressor failure risk** - Schedule immediate inspection
- ⚠️ **Refrigerant leak** - Check refrigerant levels
- ⚠️ **Coil blockage** - Clean evaporator/condenser coils
- ⚠️ **Fan motor issues** - Inspect fan bearings and motor

### 🟡 **Moderate Issues (Rows 13-14, 20-21):**
- **Undercooling:** T_Supply 11-15°C (too cold)
- **Low Power:** Power 1.0-1.5 kW (inefficient operation)
- **Low Humidity:** RH_Supply 45-55% (poor dehumidification)

**Expected Recommendations:**
- ⚠️ **Thermostat calibration** - Check setpoint accuracy
- ⚠️ **Sensor drift** - Verify temperature sensors
- ⚠️ **Control issues** - Inspect BMS settings

### ✅ **Normal Operations (Other rows):**
- T_Supply: 18-19°C
- T_Return: 23-24°C
- Power: 1.9-2.3 kW
- Normal operation baseline

## How to Test

### Option 1: Web Application
```powershell
python app_new.py
```
1. Open http://localhost:5000
2. Upload `test_data_faulty.csv`
3. View anomaly scores and maintenance recommendations
4. Check risk levels (CRITICAL, HIGH, MEDIUM, LOW)

### Option 2: Direct Prediction Script
```powershell
python predict_maintenance.py --input test_data_faulty.csv --output results.json
```

### Option 3: Compare Normal vs Faulty
1. Upload `test_data.csv` - see mostly normal results
2. Upload `test_data_faulty.csv` - see critical alerts
3. Compare anomaly scores and recommendations

## Expected Output Format

```json
{
  "overall_status": "CRITICAL",
  "anomaly_score": 0.85,
  "failure_probability": 0.92,
  "time_to_failure_hours": 24,
  "recommendations": [
    "URGENT: Compressor showing signs of failure - schedule immediate inspection",
    "High temperature differential indicates refrigerant leak",
    "Excessive power consumption - check for system overload",
    "Humidity levels critical - inspect dehumidification system"
  ],
  "affected_components": [
    "Compressor",
    "Refrigerant System", 
    "Temperature Sensors",
    "Humidity Control"
  ]
}
```

## Interpreting Results

### Anomaly Score
- **0.0 - 0.3:** Normal operation
- **0.3 - 0.6:** Minor issues, schedule routine maintenance
- **0.6 - 0.8:** Significant issues, schedule inspection soon
- **0.8 - 1.0:** Critical issues, immediate action required

### Failure Probability
- **< 20%:** Low risk
- **20-50%:** Moderate risk, monitor closely
- **50-80%:** High risk, schedule maintenance
- **> 80%:** Critical risk, immediate intervention needed

### Risk Levels
- **CRITICAL:** Immediate action required (within 24 hours)
- **HIGH:** Schedule within 1 week
- **MEDIUM:** Schedule within 1 month
- **LOW:** Routine maintenance cycle

## Dataset Column Descriptions

| Column | Description | Normal Range | Faulty Range |
|--------|-------------|--------------|--------------|
| T_Supply | Supply air temperature (°C) | 17-20°C | < 15°C or > 25°C |
| T_Return | Return air temperature (°C) | 22-25°C | < 20°C or > 28°C |
| SP_Return | Setpoint return temp (°C) | 22°C | Fixed |
| T_Saturation | Saturation temperature (°C) | 14-16°C | < 13°C or > 17°C |
| T_Outdoor | Outdoor temperature (°C) | 5-15°C | Varies |
| RH_Supply | Supply humidity (%) | 60-65% | < 50% or > 80% |
| RH_Return | Return humidity (%) | 35-45% | < 30% or > 60% |
| RH_Outdoor | Outdoor humidity (%) | 70-80% | Varies |
| Energy | Energy consumption (kWh) | 0.55-0.65 | > 0.8 |
| Power | Power consumption (kW) | 1.9-2.5 | < 1.5 or > 3.5 |

## Notes
- Data uses **semicolon (;)** as delimiter (European CSV format)
- Timestamp format: `YYYY-MM-DD HH:MM:SS`
- All temperature values in Celsius
- 15-minute interval readings
