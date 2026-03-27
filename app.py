from flask import Flask, request, render_template, session, send_file, Response, jsonify
import numpy as np
import pandas as pd
import tensorflow as tf
import joblib
import os
import uuid
import json
from datetime import datetime
from load_model_accuracy import load_accuracies
from werkzeug.utils import secure_filename
import threading

app = Flask(__name__)
app.secret_key = os.environ.get('SECRET_KEY', 'hvac-secret-key-change-in-production')
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB max file size

# Create uploads folder if not exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Dictionary to store progress for batch processing
progress_data = {}

# Load models and scalers
model_sensor = tf.keras.models.load_model('models/model_sensor.h5')
scaler_sensor = joblib.load('models/scaler_sensor.pkl')

model_equip = tf.keras.models.load_model('models/model_equip.h5')
scaler_equip = joblib.load('models/scaler_equip.pkl')

model_sys = tf.keras.models.load_model('models/model_sys.h5')
scaler_sys = joblib.load('models/scaler_sys.pkl')

# Load forecasting models and scalers (if available)
forecast_models = {}
forecast_scalers = {}
forecast_configs = {}

def load_forecasting_models():
    """Load forecasting models if they exist"""
    model_types = ['sensor', 'equipment', 'system']
    for model_type in model_types:
        model_path = f'models/forecast_{model_type}.h5'
        scaler_path = f'models/forecast_scaler_{model_type}.pkl'
        config_path = f'models/forecast_{model_type}_config.json'
        
        if os.path.exists(model_path) and os.path.exists(scaler_path):
            try:
                forecast_models[model_type] = tf.keras.models.load_model(model_path)
                forecast_scalers[model_type] = joblib.load(scaler_path)
                if os.path.exists(config_path):
                    with open(config_path, 'r') as f:
                        forecast_configs[model_type] = json.load(f)
                print(f"✓ Loaded {model_type} forecasting model")
            except Exception as e:
                print(f"✗ Failed to load {model_type} forecasting model: {e}")

load_forecasting_models()

@app.route('/')
def index():
    return render_template('home.html')

@app.route('/batch')
def batch_upload():
    return render_template('batch_upload.html')

@app.route('/single')
def single_predict():
    # Initialize history in session if not exists
    if 'prediction_history' not in session:
        session['prediction_history'] = []
    return render_template('index.html', history=session['prediction_history'])

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get inputs from form
        sensor_temp = float(request.form['sensor_temp'])
        sensor_pressure = float(request.form['sensor_pressure'])
        sensor_humidity = float(request.form['sensor_humidity'])
        runtime_hours = float(request.form.get('runtime_hours', 0))
        load_factor = float(request.form.get('load_factor', 0))
        zone_temp_avg = float(request.form.get('zone_temp_avg', 0))
        zone_humidity_avg = float(request.form.get('zone_humidity_avg', 0))

        # Prepare sensor input
        X_sensor = scaler_sensor.transform([[sensor_temp, sensor_pressure, sensor_humidity]])
        sensor_pred = model_sensor.predict(X_sensor, verbose=0)[0]  # shape: (3,)
        sensor_names = ['Temperature', 'Pressure', 'Humidity']
        failed_sensors = [name for name, prob in zip(sensor_names, sensor_pred) if prob > 0.5]

        # Prepare equipment input
        X_equip = scaler_equip.transform([[sensor_temp, sensor_pressure, sensor_humidity, runtime_hours, load_factor]])
        equip_pred = model_equip.predict(X_equip, verbose=0)[0][0]

        # Prepare system input
        X_sys = scaler_sys.transform([[sensor_temp, sensor_pressure, sensor_humidity, runtime_hours, load_factor, zone_temp_avg, zone_humidity_avg]])
        sys_pred = model_sys.predict(X_sys, verbose=0)[0][0]

        # Load model accuracies
        acc = load_accuracies()

        # Create prediction record
        prediction_record = {
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'inputs': {
                'sensor_temp': sensor_temp,
                'sensor_pressure': sensor_pressure,
                'sensor_humidity': sensor_humidity,
                'runtime_hours': runtime_hours,
                'load_factor': load_factor,
                'zone_temp_avg': zone_temp_avg,
                'zone_humidity_avg': zone_humidity_avg
            },
            'results': {
                'sensor_pred': [round(float(p), 4) for p in sensor_pred],
                'failed_sensors': failed_sensors,
                'equip_pred': int(equip_pred > 0.5),
                'equip_confidence': round(float(equip_pred), 4),
                'sys_pred': int(sys_pred > 0.5),
                'sys_confidence': round(float(sys_pred), 4)
            }
        }

        # Add to session history (keep last 10 predictions)
        if 'prediction_history' not in session:
            session['prediction_history'] = []
        
        session['prediction_history'].insert(0, prediction_record)
        session['prediction_history'] = session['prediction_history'][:10]
        session.modified = True

        return render_template('index.html', 
                             prediction=prediction_record,
                             history=session['prediction_history'],
                             accuracies=acc)
    except Exception as e:
        return render_template('index.html', 
                             error=str(e),
                             history=session.get('prediction_history', []))

@app.route('/process_batch', methods=['POST'])
def process_batch():
    try:
        if 'file' not in request.files:
            return render_template('batch_upload.html', error='No file uploaded')
        
        file = request.files['file']
        if file.filename == '':
            return render_template('batch_upload.html', error='No file selected')
        
        if not file.filename.endswith(('.csv', '.xlsx', '.xls')):
            return render_template('batch_upload.html', error='Only CSV or Excel files are allowed')
        
        # Read the uploaded file
        filename = secure_filename(file.filename)
        if filename.endswith('.csv'):
            df = pd.read_csv(file)
        else:
            df = pd.read_excel(file)
        
        # Validate required columns
        required_cols = ['sensor_temp', 'sensor_pressure', 'sensor_humidity']
        optional_cols = ['runtime_hours', 'load_factor', 'zone_temp_avg', 'zone_humidity_avg']
        
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            return render_template('batch_upload.html', 
                                 error=f'Missing required columns: {", ".join(missing_cols)}')
        
        # Add optional columns with default values if missing
        for col in optional_cols:
            if col not in df.columns:
                df[col] = 0
        
        # Generate unique job ID and store in session
        job_id = str(uuid.uuid4())
        session['current_job_id'] = job_id
        progress_data[job_id] = {'progress': 0, 'status': 'processing', 'total': len(df)}
        
        # Start background processing
        thread = threading.Thread(target=process_file_background, 
                                 args=(df, filename, job_id))
        thread.daemon = True
        thread.start()
        
        return render_template('batch_progress.html', job_id=job_id, filename=filename, total_records=len(df))
    
    except Exception as e:
        return render_template('batch_upload.html', error=f'Error processing file: {str(e)}')

def process_file_background(df, filename, job_id):
    try:
        total = len(df)
        # Process predictions
        predictions = []
        for idx, row in df.iterrows():
            # Update progress
            progress_data[job_id]['progress'] = idx + 1
            # Sensor prediction
            X_sensor = scaler_sensor.transform([[
                row['sensor_temp'], row['sensor_pressure'], row['sensor_humidity']
            ]])
            sensor_pred = model_sensor.predict(X_sensor, verbose=0)[0]
            
            # Equipment prediction
            X_equip = scaler_equip.transform([[
                row['sensor_temp'], row['sensor_pressure'], row['sensor_humidity'],
                row['runtime_hours'], row['load_factor']
            ]])
            equip_pred = model_equip.predict(X_equip, verbose=0)[0][0]
            
            # System prediction
            X_sys = scaler_sys.transform([[
                row['sensor_temp'], row['sensor_pressure'], row['sensor_humidity'],
                row['runtime_hours'], row['load_factor'],
                row['zone_temp_avg'], row['zone_humidity_avg']
            ]])
            sys_pred = model_sys.predict(X_sys, verbose=0)[0][0]
            
            predictions.append({
                'sensor_temp_failure': int(sensor_pred[0] > 0.5),
                'sensor_pressure_failure': int(sensor_pred[1] > 0.5),
                'sensor_humidity_failure': int(sensor_pred[2] > 0.5),
                'equipment_failure': int(equip_pred > 0.5),
                'system_failure': int(sys_pred > 0.5),
                'sensor_temp_confidence': round(float(sensor_pred[0]), 4),
                'sensor_pressure_confidence': round(float(sensor_pred[1]), 4),
                'sensor_humidity_confidence': round(float(sensor_pred[2]), 4),
                'equipment_confidence': round(float(equip_pred), 4),
                'system_confidence': round(float(sys_pred), 4)
            })
        
        # Add predictions to dataframe
        pred_df = pd.DataFrame(predictions)
        result_df = pd.concat([df, pred_df], axis=1)
        
        # Save result file
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_filename = f'processed_{timestamp}_{filename}'
        output_path = os.path.join(app.config['UPLOAD_FOLDER'], output_filename)
        
        if filename.endswith('.csv'):
            result_df.to_csv(output_path, index=False)
        else:
            result_df.to_excel(output_path, index=False)
        
        # Update progress to complete
        progress_data[job_id]['status'] = 'complete'
        progress_data[job_id]['progress'] = total
        progress_data[job_id]['filename'] = output_filename
        progress_data[job_id]['original_filename'] = filename
        progress_data[job_id]['download_path'] = f'/download/{output_filename}'
        
    except Exception as e:
        progress_data[job_id]['status'] = 'error'
        progress_data[job_id]['error'] = str(e)

@app.route('/progress/<job_id>')
def get_progress(job_id):
    if job_id in progress_data:
        return jsonify(progress_data[job_id])
    return jsonify({'status': 'not_found'}), 404

@app.route('/download/<filename>')
def download_file(filename):
    try:
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        return send_file(filepath, as_attachment=True)
    except Exception as e:
        return f"Error downloading file: {str(e)}", 404

# ============================================================================
# FORECASTING ROUTES
# ============================================================================

@app.route('/forecast')
def forecast_upload():
    """Render forecasting upload page"""
    models_available = len(forecast_models) > 0
    available_models = list(forecast_models.keys())
    return render_template('forecast_upload.html', 
                         models_available=models_available,
                         available_models=available_models)

@app.route('/forecast_predict', methods=['POST'])
def forecast_predict():
    """Process forecasting prediction from uploaded CSV"""
    try:
        if 'file' not in request.files:
            return render_template('forecast_upload.html', 
                                 error='No file uploaded',
                                 models_available=len(forecast_models) > 0,
                                 available_models=list(forecast_models.keys()))
        
        file = request.files['file']
        model_type = request.form.get('model_type', 'system')
        
        if file.filename == '':
            return render_template('forecast_upload.html', 
                                 error='No file selected',
                                 models_available=len(forecast_models) > 0,
                                 available_models=list(forecast_models.keys()))
        
        if not file.filename.endswith('.csv'):
            return render_template('forecast_upload.html', 
                                 error='Only CSV files are allowed for forecasting',
                                 models_available=len(forecast_models) > 0,
                                 available_models=list(forecast_models.keys()))
        
        # Check if model is available
        if model_type not in forecast_models:
            return render_template('forecast_upload.html', 
                                 error=f'{model_type.capitalize()} forecasting model not found. Please train the model first.',
                                 models_available=len(forecast_models) > 0,
                                 available_models=list(forecast_models.keys()))
        
        # Read CSV
        df = pd.read_csv(file)
        
        # Get configuration for this model
        config = forecast_configs.get(model_type, {})
        sequence_length = config.get('sequence_length', 24)
        forecast_horizon = config.get('forecast_horizon', 12)
        features = config.get('features', [])
        
        # Validate columns
        missing_cols = [col for col in features if col not in df.columns]
        if missing_cols:
            return render_template('forecast_upload.html', 
                                 error=f'Missing required columns: {", ".join(missing_cols)}',
                                 models_available=len(forecast_models) > 0,
                                 available_models=list(forecast_models.keys()))
        
        # Check if we have enough data
        if len(df) < sequence_length:
            return render_template('forecast_upload.html', 
                                 error=f'Need at least {sequence_length} rows of data for forecasting. You have {len(df)} rows.',
                                 models_available=len(forecast_models) > 0,
                                 available_models=list(forecast_models.keys()))
        
        # Prepare data for forecasting
        recent_data = df[features].tail(sequence_length)
        
        # Scale the data
        scaler = forecast_scalers[model_type]
        X_scaled = scaler.transform(recent_data.values)
        X_input = X_scaled.reshape(1, sequence_length, len(features))
        
        # Make prediction
        model = forecast_models[model_type]
        predictions = model.predict(X_input, verbose=0)[0]
        
        # Calculate time to failure
        time_to_failure_results = calculate_time_to_failure(predictions, threshold=0.5)
        
        # Generate recommendations
        recommendations = generate_recommendations(
            predictions, time_to_failure_results, model_type, forecast_horizon
        )
        
        # Prepare forecast timeline
        forecast_timeline = []
        time_step_minutes = 5
        
        for step in range(forecast_horizon):
            time_ahead = (step + 1) * time_step_minutes
            if predictions.shape[1] > 1:
                # Multiple outputs (sensor model)
                probs = {
                    'temperature': float(predictions[step, 0]),
                    'pressure': float(predictions[step, 1]),
                    'humidity': float(predictions[step, 2])
                }
            else:
                # Single output
                probs = {'failure': float(predictions[step, 0])}
            
            forecast_timeline.append({
                'step': step + 1,
                'time_ahead_minutes': time_ahead,
                'time_ahead_hours': round(time_ahead / 60, 2),
                'probabilities': probs
            })
        
        # Prepare result data
        result_data = {
            'model_type': model_type,
            'filename': file.filename,
            'data_points_used': len(recent_data),
            'sequence_length': sequence_length,
            'forecast_horizon': forecast_horizon,
            'forecast_horizon_minutes': forecast_horizon * time_step_minutes,
            'forecast_horizon_hours': round((forecast_horizon * time_step_minutes) / 60, 2),
            'recommendations': recommendations,
            'forecast_timeline': forecast_timeline,
            'time_to_failure': time_to_failure_results,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        
        return render_template('forecast_result.html', result=result_data)
    
    except Exception as e:
        import traceback
        traceback.print_exc()
        return render_template('forecast_upload.html', 
                             error=f'Error processing forecast: {str(e)}',
                             models_available=len(forecast_models) > 0,
                             available_models=list(forecast_models.keys()))

def calculate_time_to_failure(predictions, threshold=0.5, time_step_minutes=5):
    """Calculate estimated time to failure based on predictions"""
    results = {}
    
    # Handle both single and multi-output predictions
    if len(predictions.shape) == 1:
        predictions = predictions.reshape(-1, 1)
    
    for output_idx in range(predictions.shape[1]):
        failure_probs = predictions[:, output_idx]
        
        # Find first time step where probability exceeds threshold
        failure_steps = np.where(failure_probs >= threshold)[0]
        
        if len(failure_steps) > 0:
            first_failure_step = failure_steps[0]
            time_to_failure = (first_failure_step + 1) * time_step_minutes
            max_probability = failure_probs[first_failure_step]
            
            results[f'output_{output_idx}'] = {
                'time_to_failure_minutes': int(time_to_failure),
                'time_to_failure_hours': round(time_to_failure / 60, 2),
                'failure_probability': round(float(max_probability), 3),
                'failure_step': int(first_failure_step)
            }
        else:
            results[f'output_{output_idx}'] = {
                'time_to_failure_minutes': None,
                'time_to_failure_hours': None,
                'failure_probability': round(float(np.max(failure_probs)), 3),
                'failure_step': None,
                'status': 'No failure predicted in forecast horizon'
            }
    
    return results

def generate_recommendations(predictions, time_to_failure_info, model_type, forecast_horizon):
    """Generate maintenance recommendations based on predictions"""
    recommendations = []
    
    # Check each output
    for output_key, info in time_to_failure_info.items():
        if info.get('time_to_failure_hours') is not None:
            time_hours = info['time_to_failure_hours']
            probability = info['failure_probability']
            
            # Determine urgency
            if time_hours < 1:
                urgency = 'CRITICAL'
                urgency_color = 'danger'
                action = 'Immediate maintenance required'
            elif time_hours < 2:
                urgency = 'HIGH'
                urgency_color = 'warning'
                action = 'Schedule maintenance within 1 hour'
            elif time_hours < 4:
                urgency = 'MEDIUM'
                urgency_color = 'info'
                action = 'Schedule maintenance within 4 hours'
            else:
                urgency = 'LOW'
                urgency_color = 'secondary'
                action = 'Monitor and schedule preventive maintenance'
            
            # Specific recommendations based on model type
            if model_type == 'sensor':
                component = get_sensor_component(output_key)
                recommendation = {
                    'component': component,
                    'urgency': urgency,
                    'urgency_color': urgency_color,
                    'time_to_failure_hours': round(time_hours, 2),
                    'failure_probability': round(probability * 100, 1),
                    'action': action,
                    'details': f'Check {component} sensor for degradation or calibration issues'
                }
            elif model_type == 'equipment':
                recommendation = {
                    'component': 'HVAC Equipment',
                    'urgency': urgency,
                    'urgency_color': urgency_color,
                    'time_to_failure_hours': round(time_hours, 2),
                    'failure_probability': round(probability * 100, 1),
                    'action': action,
                    'details': 'Inspect compressor, fans, and mechanical components'
                }
            else:  # system
                recommendation = {
                    'component': 'HVAC System',
                    'urgency': urgency,
                    'urgency_color': urgency_color,
                    'time_to_failure_hours': round(time_hours, 2),
                    'failure_probability': round(probability * 100, 1),
                    'action': action,
                    'details': 'Full system diagnostic required. Check all subsystems.'
                }
            
            recommendations.append(recommendation)
        else:
            # No immediate failure predicted
            max_prob = info.get('failure_probability', 0)
            if max_prob > 0.3:
                component = get_component_name(model_type, output_key)
                recommendations.append({
                    'component': component,
                    'urgency': 'MONITORING',
                    'urgency_color': 'primary',
                    'time_to_failure_hours': None,
                    'failure_probability': round(max_prob * 100, 1),
                    'action': 'Continue monitoring',
                    'details': f'Elevated probability ({max_prob*100:.1f}%) detected. Monitor closely.'
                })
    
    # If no recommendations, system is healthy
    if not recommendations:
        recommendations.append({
            'component': f'{model_type.upper()} System',
            'urgency': 'HEALTHY',
            'urgency_color': 'success',
            'time_to_failure_hours': None,
            'failure_probability': 0.0,
            'action': 'No maintenance required',
            'details': 'System operating normally within forecast horizon'
        })
    
    return recommendations

def get_sensor_component(output_key):
    """Map output key to sensor component name"""
    mapping = {
        'output_0': 'Temperature Sensor',
        'output_1': 'Pressure Sensor',
        'output_2': 'Humidity Sensor'
    }
    return mapping.get(output_key, 'Unknown Sensor')

def get_component_name(model_type, output_key):
    """Get component name based on model type and output"""
    if model_type == 'sensor':
        return get_sensor_component(output_key)
    elif model_type == 'equipment':
        return 'HVAC Equipment'
    else:
        return 'HVAC System'

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)
