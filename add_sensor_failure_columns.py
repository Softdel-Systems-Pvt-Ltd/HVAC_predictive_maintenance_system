import pandas as pd

# Load your dataset
csv_path = 'hvac_large_dataset.csv'
df = pd.read_csv(csv_path)

# Example logic: if sensor_failure==1, mark all as failed (or customize as needed)
df['sensor_temp_failure'] = df['sensor_failure']
df['sensor_pressure_failure'] = df['sensor_failure']
df['sensor_humidity_failure'] = df['sensor_failure']

# Save the updated CSV
out_path = 'hvac_large_dataset_with_sensor_labels.csv'
df.to_csv(out_path, index=False)
print(f"Updated CSV saved to {out_path}")
