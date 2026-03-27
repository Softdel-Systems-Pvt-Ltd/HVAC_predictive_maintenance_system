from data_processing import prepare_data
from hvac_model import build_model, train_model
import joblib
import numpy as np

# Define features/labels for sensor/equipment/system levels
sensor_features = ['sensor_temp', 'sensor_pressure', 'sensor_humidity']
sensor_labels = ['sensor_temp_failure', 'sensor_pressure_failure', 'sensor_humidity_failure']
equipment_features = sensor_features + ['runtime_hours', 'load_factor']
system_features = equipment_features + ['zone_temp_avg', 'zone_humidity_avg']

data_path = 'hvac_large_dataset.csv'

# Train sensor level model
X_train_s, X_val_s, y_train_s, y_val_s, scaler_s = prepare_data(data_path, sensor_features, sensor_labels)
model_sensor = build_model((len(sensor_features),), output_dim=3)
model_sensor, history_sensor = train_model(model_sensor, X_train_s, y_train_s, X_val_s, y_val_s)
model_sensor.save('models/model_sensor.h5')
joblib.dump(scaler_s, 'models/scaler_sensor.pkl')

# Calculate sensor model accuracy
sensor_val_pred = (model_sensor.predict(X_val_s) > 0.5).astype(int)
sensor_accuracy = (sensor_val_pred == y_val_s).mean()
with open('sensor_model_accuracy.txt', 'w') as f:
    f.write(f'{sensor_accuracy:.4f}')

# Train equipment level model
X_train_e, X_val_e, y_train_e, y_val_e, scaler_e = prepare_data(data_path, equipment_features, 'equipment_failure')
model_equip = build_model((len(equipment_features),))
model_equip, history_equip = train_model(model_equip, X_train_e, y_train_e, X_val_e, y_val_e)
model_equip.save('models/model_equip.h5')
joblib.dump(scaler_e, 'models/scaler_equip.pkl')

equip_val_pred = (model_equip.predict(X_val_e) > 0.5).astype(int)
equip_accuracy = (equip_val_pred.flatten() == y_val_e).mean()
with open('equip_model_accuracy.txt', 'w') as f:
    f.write(f'{equip_accuracy:.4f}')

# Train system level model
X_train_sys, X_val_sys, y_train_sys, y_val_sys, scaler_sys = prepare_data(data_path, system_features, 'hvac_failure')
model_sys = build_model((len(system_features),))
model_sys, history_sys = train_model(model_sys, X_train_sys, y_train_sys, X_val_sys, y_val_sys)
model_sys.save('models/model_sys.h5')
joblib.dump(scaler_sys, 'models/scaler_sys.pkl')

sys_val_pred = (model_sys.predict(X_val_sys) > 0.5).astype(int)
sys_accuracy = (sys_val_pred.flatten() == y_val_sys).mean()
with open('sys_model_accuracy.txt', 'w') as f:
    f.write(f'{sys_accuracy:.4f}')
