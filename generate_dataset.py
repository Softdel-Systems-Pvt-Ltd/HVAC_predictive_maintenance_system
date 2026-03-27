import pandas as pd
import numpy as np

np.random.seed(42)

rows = 100000
timestamps = pd.date_range('2025-11-01', periods=rows, freq='5s')

sensor_temp = np.random.normal(25, 3, rows)
sensor_pressure = np.random.normal(1.1, 0.1, rows)
sensor_humidity = np.random.normal(50, 5, rows)
runtime_hours = np.random.randint(100, 500, rows)
load_factor = np.clip(np.random.normal(0.85, 0.1, rows), 0, 1.2)
zone_temp_avg = sensor_temp + np.random.normal(0, 0.5, rows)
zone_humidity_avg = sensor_humidity + np.random.normal(0, 2.0, rows)

# Synthetic failure flags based on thresholds + noise
sensor_temp_failure = (sensor_temp > 27).astype(int)
sensor_pressure_failure = (sensor_pressure > 1.25).astype(int)
sensor_humidity_failure = (sensor_humidity > 55).astype(int)
sensor_failure = (sensor_temp_failure | sensor_pressure_failure | sensor_humidity_failure).astype(int)
equipment_failure = sensor_failure & (runtime_hours > 300) & (load_factor > 0.9)
hvac_failure = equipment_failure & (zone_temp_avg > 26)

df = pd.DataFrame({
    'timestamp': timestamps,
    'sensor_temp': sensor_temp,
    'sensor_pressure': sensor_pressure,
    'sensor_humidity': sensor_humidity,
    'runtime_hours': runtime_hours,
    'load_factor': load_factor,
    'zone_temp_avg': zone_temp_avg,
    'zone_humidity_avg': zone_humidity_avg,
    'sensor_temp_failure': sensor_temp_failure,
    'sensor_pressure_failure': sensor_pressure_failure,
    'sensor_humidity_failure': sensor_humidity_failure,
    'sensor_failure': sensor_failure,
    'equipment_failure': equipment_failure.astype(int),
    'hvac_failure': hvac_failure.astype(int)
})

df.to_csv('hvac_large_dataset.csv', index=False)

print("Synthetic hvac_large_dataset.csv created")
