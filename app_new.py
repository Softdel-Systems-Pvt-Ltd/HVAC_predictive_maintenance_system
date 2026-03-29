"""
HVAC Predictive Maintenance System
Flask Web Application

This application provides a web interface for:
1. Uploading HVAC sensor data
2. Real-time anomaly detection
3. Failure prediction with LSTM models
4. Maintenance recommendations
"""

from flask import Flask, render_template, request, jsonify, redirect, url_for
import pandas as pd
import numpy as np
import os
import yaml
from datetime import datetime
from werkzeug.utils import secure_filename
import traceback

# Import custom modules
from src.data_processor import HVACDataProcessor
from src.anomaly_detector import HVACAnomalyDetector
from src.lstm_predictor import HVACLSTMPredictor

# Initialize Flask app
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['UPLOAD_FOLDER'] = 'uploads'

# Load configuration
with open('config.yaml', 'r') as f:
    config = yaml.safe_load(f)

# Global variables for models
processor = None
anomaly_detector = None
lstm_predictor = None
scaler = None

# Create upload folder
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)


def load_models():
    """Load trained models on startup."""
    global processor, anomaly_detector, lstm_predictor, scaler
    
    print("🔄 Loading models...")
    
    try:
        # Initialize processor
        processor = HVACDataProcessor()
        
        # Load scaler
        try:
            scaler = processor.load_scaler()
            print("✅ Scaler loaded")
        except Exception as e:
            print(f"⚠️ Scaler not found: {e}")
        
        # Load anomaly detector
        try:
            anomaly_detector = HVACAnomalyDetector()
            anomaly_detector.load_models()
            print("✅ Anomaly detector loaded")
        except Exception as e:
            print(f"⚠️ Anomaly detector not found: {e}")
        
        # Load LSTM predictor
        try:
            lstm_predictor = HVACLSTMPredictor()
            model_path = os.path.join(config['models']['predictive_dir'], 
                                     'hvac_lstm_model.h5')
            if os.path.exists(model_path):
                lstm_predictor.load_model(model_path)
                print("✅ LSTM predictor loaded")
        except Exception as e:
            print(f"⚠️ LSTM predictor not found: {e}")
        
        print("✅ All available models loaded successfully")
        
    except Exception as e:
        print(f"❌ Error loading models: {e}")
        traceback.print_exc()


@app.route('/')
def index():
    """Home page."""
    models_status = {
        'anomaly_detector': anomaly_detector is not None,
        'lstm_predictor': lstm_predictor is not None,
        'scaler': scaler is not None
    }
    return render_template('index_new.html', models_status=models_status)


@app.route('/upload')
def upload_page():
    """Upload page."""
    return render_template('upload_new.html')


@app.route('/dashboard')
def dashboard():
    """Dashboard page with real-time monitoring."""
    models_status = {
        'anomaly_detector': anomaly_detector is not None,
        'lstm_predictor': lstm_predictor is not None,
        'scaler': scaler is not None
    }
    return render_template('dashboard.html', models_status=models_status)


@app.route('/test-chart')
def test_chart():
    """Test chart page for debugging."""
    return render_template('test_dashboard_simple.html')


@app.route('/api/dashboard/stats')
def dashboard_stats():
    """Get dashboard statistics."""
    try:
        # Get recent upload files
        uploads_dir = app.config['UPLOAD_FOLDER']
        recent_files = []
        
        if os.path.exists(uploads_dir):
            files = sorted(
                [f for f in os.listdir(uploads_dir) if f.endswith('.csv')],
                key=lambda x: os.path.getmtime(os.path.join(uploads_dir, x)),
                reverse=True
            )[:5]
            
            for f in files:
                filepath = os.path.join(uploads_dir, f)
                recent_files.append({
                    'name': f,
                    'size_kb': round(os.path.getsize(filepath) / 1024, 2),
                    'timestamp': datetime.fromtimestamp(
                        os.path.getmtime(filepath)
                    ).isoformat()
                })
        
        # Get model status
        stats = {
            'timestamp': datetime.now().isoformat(),
            'system_status': 'operational',
            'models_loaded': {
                'anomaly_detector': anomaly_detector is not None,
                'lstm_predictor': lstm_predictor is not None,
                'scaler': scaler is not None
            },
            'recent_analyses': len(recent_files),
            'recent_files': recent_files,
            'total_uploads': len([f for f in os.listdir(uploads_dir) if f.endswith('.csv')]) if os.path.exists(uploads_dir) else 0
        }
        
        return jsonify(stats)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/dashboard/analyze', methods=['POST'])
def dashboard_analyze():
    """Analyze recent data for dashboard."""
    try:
        # Get the most recent uploaded file
        uploads_dir = app.config['UPLOAD_FOLDER']
        
        print(f"\n🔍 Dashboard analysis requested...")
        print(f"📂 Uploads directory: {uploads_dir}")
        
        if not os.path.exists(uploads_dir):
            print(f"❌ Uploads directory doesn't exist")
            return jsonify({'error': 'No data available. Please upload data first.'}), 404
        
        files = sorted(
            [f for f in os.listdir(uploads_dir) if f.endswith('.csv')],
            key=lambda x: os.path.getmtime(os.path.join(uploads_dir, x)),
            reverse=True
        )
        
        if not files:
            print(f"❌ No CSV files found in uploads directory")
            return jsonify({'error': 'No data files found. Please upload data first.'}), 404
        
        # Load most recent file
        filepath = os.path.join(uploads_dir, files[0])
        print(f"📄 Analyzing most recent file: {files[0]}")
        
        try:
            df = pd.read_csv(filepath)
            if len(df.columns) == 1 and ';' in df.columns[0]:
                print(f"  ⚠️ Detected semicolon delimiter, reloading...")
                df = pd.read_csv(filepath, sep=';')
        except Exception as e:
            print(f"  ⚠️ Error reading CSV, trying semicolon delimiter: {e}")
            df = pd.read_csv(filepath, sep=';')
        
        print(f"  ✅ Loaded {len(df)} rows, {len(df.columns)} columns")
        print(f"  📋 Columns: {list(df.columns)[:10]}...")
        
        # Generate predictions
        print(f"🎯 Generating predictions...")
        results = generate_predictions(df)
        
        print(f"✅ Analysis complete!")
        
        # Ensure JSON serializable before returning
        try:
            # Test if results can be JSON serialized
            import json
            _test = json.dumps(results)
            return jsonify(results)
        except TypeError as json_error:
            print(f"❌ JSON serialization error: {json_error}")
            print(f"   Problematic data type in results")
            # Return error with more details
            return jsonify({
                'error': f'JSON serialization failed: {str(json_error)}',
                'has_anomaly_detection': 'anomaly_detection' in results,
                'has_failure_prediction': 'failure_prediction' in results
            }), 500
    
    except Exception as e:
        print(f"❌ Dashboard analysis error: {str(e)}")
        traceback.print_exc()
        return jsonify({'error': f'Analysis failed: {str(e)}'}), 500


@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction request."""
    try:
        # Check if file was uploaded
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not file.filename.endswith('.csv'):
            return jsonify({'error': 'Only CSV files are supported'}), 400
        
        # Save uploaded file
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        saved_filename = f"{timestamp}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], saved_filename)
        file.save(filepath)
        
        print(f"📂 File uploaded: {filepath}")
        
        # Load and process data - handle both comma and semicolon delimiters
        try:
            df = pd.read_csv(filepath)
            # Check if it was read correctly (multiple columns)
            if len(df.columns) == 1 and ';' in df.columns[0]:
                print("⚠️ Detected semicolon delimiter, reloading...")
                df = pd.read_csv(filepath, sep=';')
        except Exception as e:
            # Try with semicolon delimiter
            try:
                df = pd.read_csv(filepath, sep=';')
            except:
                raise ValueError(f"❌ Could not read CSV file: {e}")
        
        print(f"📋 Loaded {len(df)} rows with columns: {list(df.columns)}")
        
        # Basic validation
        if len(df) < config['processing']['sequence_length']:
            return jsonify({
                'error': f'Insufficient data. Need at least {config["processing"]["sequence_length"]} rows'
            }), 400
        
        # Process data
        print("🔧 Processing data...")
        
        # Check if required timestamp column exists
        timestamp_col = config['processing']['timestamp_col']
        if timestamp_col not in df.columns:
            return jsonify({
                'error': f'Missing required column: {timestamp_col}. Available columns: {list(df.columns)}'
            }), 400
        
        # Parse timestamp
        df[timestamp_col] = pd.to_datetime(df[timestamp_col])
        
        # Get predictions
        results = generate_predictions(df)
        
        return jsonify(results)
    
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


def convert_to_serializable(obj):
    """
    Convert numpy types to Python native types for JSON serialization.
    Rounds floating point numbers to reasonable precision.
    """
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return round(float(obj), 3)  # Round floats to 3 decimal places
    elif isinstance(obj, float):
        return round(obj, 3)  # Also round regular Python floats
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        # Special handling for rul_hours to round to 1 decimal
        result = {}
        for key, value in obj.items():
            if key == 'rul_hours' and isinstance(value, (int, float, np.floating)):
                result[key] = round(float(value), 1)
            else:
                result[key] = convert_to_serializable(value)
        return result
    elif isinstance(obj, list):
        return [convert_to_serializable(item) for item in obj]
    return obj


def generate_predictions(df):
    """
    Generate predictions for uploaded data.
    
    Args:
        df: Input DataFrame
        
    Returns:
        Dictionary with predictions and recommendations
    """
    results = {
        'timestamp': datetime.now().isoformat(),
        'data_points': len(df),
        'anomaly_detection': None,
        'failure_prediction': None,
        'recommendations': []
    }
    
    # Use the data processor to engineer features (same as training)
    try:
        print("🔧 Engineering features using data processor...")
        
        # Initialize a temporary processor
        temp_processor = HVACDataProcessor()
        
        # Parse timestamp and ensure correct format
        timestamp_col = config['processing']['timestamp_col']
        if timestamp_col not in df.columns:
            raise ValueError(f"Missing timestamp column: {timestamp_col}")
        
        # Store timestamp column for the processor
        temp_processor.timestamp_col = timestamp_col
        df[timestamp_col] = pd.to_datetime(df[timestamp_col], utc=True)
        
        # Engineer features using the same pipeline as training
        df_processed = temp_processor.engineer_features(df)
        
        # Handle missing values
        df_processed = temp_processor.handle_missing_values(df_processed)
        
        # Get ALL numeric feature columns (excluding timestamp) - needed for scaler
        all_feature_cols = df_processed.select_dtypes(include=[np.number]).columns.tolist()
        
        print(f"  ✅ Engineered {len(all_feature_cols)} total features")
        
    except Exception as e:
        print(f"⚠️ Feature engineering error: {e}")
        traceback.print_exc()
        results['error'] = f"Feature engineering failed: {str(e)}"
        return results
    
    # ==========================================================================
    # ANOMALY DETECTION
    # ==========================================================================
    if anomaly_detector is not None and scaler is not None:
        try:
            print("🔍 Running anomaly detection...")
            
            # Normalize features using ALL features (as per training)
            X_anomaly = df_processed[all_feature_cols].values
            X_anomaly_scaled = scaler.transform(X_anomaly)
            
            # Detect anomalies
            ensemble_pred, individual_pred = anomaly_detector.predict_ensemble(X_anomaly_scaled)
            scores = anomaly_detector.get_anomaly_scores(X_anomaly_scaled)
            
            # Apply confidence threshold to reduce false positives
            score_threshold = config['anomaly_detection'].get('score_threshold', 0.75)
            
            # Calculate dynamic threshold based on score distribution
            # Only flag as anomalies if score is in top 10% OR significantly above mean
            score_mean = np.mean(scores['average'])
            score_std = np.std(scores['average'])
            score_90th = np.percentile(scores['average'], 90)
            
            # Use the more conservative threshold:
            # Either static threshold OR 90th percentile OR mean + 2*std
            adaptive_threshold = max(score_threshold, min(score_90th, score_mean + 2*score_std))
            
            # Only count as anomaly if both:
            # 1. Ensemble voting says it's an anomaly (ensemble_pred == -1)
            # 2. Average score exceeds adaptive threshold
            high_confidence_anomalies = (ensemble_pred == -1) & (scores['average'] >= adaptive_threshold)
            n_anomalies = np.sum(high_confidence_anomalies)
            anomaly_pct = (n_anomalies / len(ensemble_pred)) * 100
            
            results['anomaly_detection'] = {
                'total_anomalies': int(n_anomalies),
                'percentage': round(anomaly_pct, 2),
                'average_score': round(float(np.mean(scores['average'])), 3),
                'max_score': round(float(np.max(scores['average'])), 3),
                'status': 'ALERT' if n_anomalies > 0 else 'NORMAL',
                'confidence_threshold': round(float(adaptive_threshold), 3)
            }
            
            # Add recommendations for anomalies - only if significant
            if n_anomalies > 0 and anomaly_pct > 5:  # Only alert if >5% anomalous
                results['recommendations'].append({
                    'type': 'ANOMALY',
                    'urgency': 'HIGH' if anomaly_pct > 15 else 'MEDIUM',
                    'message': f'Detected {n_anomalies} high-confidence anomalies ({anomaly_pct:.1f}%)',
                    'action': 'Investigate unusual sensor readings and verify equipment status'
                })
            
            print(f"  ✅ Detected {n_anomalies} high-confidence anomalies ({anomaly_pct:.1f}%)")
            
        except Exception as e:
            print(f"⚠️ Anomaly detection error: {e}")
            traceback.print_exc()
            results['anomaly_detection'] = {'error': str(e)}
    
    # ==========================================================================
    # FAILURE PREDICTION WITH MULTI-HORIZON ANALYSIS
    # ==========================================================================
    if lstm_predictor is not None and scaler is not None:
        try:
            print("🎯 Running advanced failure prediction...")
            
            sequence_length = config['processing']['sequence_length']
            
            if len(df_processed) >= sequence_length:
                # Select the important features for LSTM (same as training)
                important_features = [
                    'T_Supply', 'T_Return', 'SP_Return', 'T_Saturation', 'T_Outdoor',
                    'RH_Supply', 'RH_Return', 'RH_Outdoor', 'Energy', 'Power',
                    'temp_diff', 'humidity_diff', 'hour_sin', 'hour_cos',
                    'day_sin', 'day_cos', 'is_weekend', 'is_business_hours'
                ]
                
                # Filter to available features
                available_features = [f for f in important_features if f in all_feature_cols]
                
                if len(available_features) < 10:
                    raise ValueError(f"Insufficient features for LSTM. Found: {available_features}")
                
                print(f"  Using {len(available_features)} features for LSTM prediction")
                
                # Use most recent data - FIRST scale ALL features, THEN select important ones
                recent_data_all = df_processed[all_feature_cols].tail(sequence_length)
                
                # Normalize using ALL features (as per training)
                X_scaled_all = scaler.transform(recent_data_all.values)
                
                # Get the indices of important features in the scaled data
                feature_indices = [all_feature_cols.index(f) for f in available_features]
                
                # Select only the important features from scaled data
                X_lstm = X_scaled_all[:, feature_indices]
                
                # Reshape for LSTM
                X_lstm = X_lstm.reshape(1, sequence_length, len(available_features))
                
                print(f"  LSTM input shape: {X_lstm.shape}")
                
                # ==============================================================
                # 1. Current State Prediction
                # ==============================================================
                prediction = lstm_predictor.predict(X_lstm)
                failure_prob = float(prediction[0][0])
                
                print(f"  Current failure probability: {failure_prob*100:.2f}%")
                
                # ==============================================================
                # 2. Multi-Horizon Predictions (1h, 3h, 6h, 12h, 24h ahead)
                # ==============================================================
                print("  📊 Generating multi-horizon predictions...")
                multi_horizon = lstm_predictor.predict_multi_horizon(
                    X_lstm, 
                    horizons=[1, 3, 6, 12, 24]
                )
                
                # ==============================================================
                # 3. Degradation Trend (next 6 hours)
                # ==============================================================
                print("  📈 Analyzing degradation trend...")
                trend = lstm_predictor.predict_degradation_trend(X_lstm, n_steps=24)
                
                # ==============================================================
                # 4. Remaining Useful Life Estimation
                # ==============================================================
                print("  ⏱️ Estimating remaining useful life...")
                rul = lstm_predictor.estimate_remaining_useful_life(X_lstm, failure_threshold=0.7)
                
                # Compile results
                results['failure_prediction'] = {
                    'current_state': {
                        'probability': round(failure_prob * 100, 2),
                        'risk_level': get_risk_level(failure_prob),
                        'status': 'CRITICAL' if failure_prob > 0.8 else 
                                 'WARNING' if failure_prob > 0.5 else 
                                 'MONITOR' if failure_prob > 0.3 else 'NORMAL'
                    },
                    'multi_horizon_forecast': multi_horizon,
                    'degradation_trend': trend,
                    'remaining_useful_life': rul
                }
                
                # ==============================================================
                # 5. Generate Time-Based Recommendations
                # ==============================================================
                
                # Critical - Immediate action
                if failure_prob > 0.8 or rul['rul_hours'] < 6:
                    rul_rounded = round(float(rul['rul_hours']), 1)
                    results['recommendations'].append({
                        'type': 'CRITICAL_FAILURE',
                        'urgency': 'CRITICAL',
                        'message': f'CRITICAL: High failure risk detected ({failure_prob*100:.1f}%)',
                        'action': '🚨 IMMEDIATE ACTION REQUIRED - Schedule emergency maintenance',
                        'timeline': 'Within 1-2 hours',
                        'rul': f"{rul_rounded} hours remaining",
                        'components_to_check': ['Compressor', 'Refrigerant levels', 'Temperature sensors', 'Control system']
                    })
                
                # High Risk - Schedule soon
                elif failure_prob > 0.6 or rul['rul_hours'] < 12:
                    rul_rounded = round(float(rul['rul_hours']), 1)
                    results['recommendations'].append({
                        'type': 'HIGH_RISK',
                        'urgency': 'HIGH',
                        'message': f'High failure risk ({failure_prob*100:.1f}%)',
                        'action': '⚠️ Schedule maintenance within 6-12 hours',
                        'timeline': 'Same day',
                        'rul': f"{rul_rounded} hours remaining",
                        'components_to_check': ['Fan motors', 'Coils', 'Humidity sensors', 'Power consumption']
                    })
                
                # Medium Risk - Plan ahead
                elif failure_prob > 0.4 or rul['rul_hours'] < 24:
                    rul_rounded = round(float(rul['rul_hours']), 1)
                    results['recommendations'].append({
                        'type': 'MEDIUM_RISK',
                        'urgency': 'MEDIUM',
                        'message': f'Moderate failure risk ({failure_prob*100:.1f}%)',
                        'action': '📅 Plan preventive maintenance within 24-48 hours',
                        'timeline': 'Within 1-2 days',
                        'rul': f"{rul_rounded} hours remaining",
                        'components_to_check': ['Filters', 'Airflow', 'Calibration', 'Settings']
                    })
                
                # Low Risk - Monitor
                elif failure_prob > 0.2:
                    rul_rounded = round(float(rul['rul_hours']), 1)
                    results['recommendations'].append({
                        'type': 'MONITORING',
                        'urgency': 'LOW',
                        'message': f'Equipment operational with minor concerns ({failure_prob*100:.1f}%)',
                        'action': '👀 Continue monitoring, schedule routine maintenance',
                        'timeline': 'Within 1 week',
                        'rul': f"{rul_rounded} hours remaining"
                    })
                
                # Add specific horizon warnings
                for horizon, data in multi_horizon.items():
                    if data['failure_probability'] > 0.7:
                        results['recommendations'].append({
                            'type': 'HORIZON_WARNING',
                            'urgency': 'HIGH',
                            'message': f"Risk increases to {data['failure_probability']*100:.1f}% in {horizon}",
                            'action': data['recommended_action'],
                            'timeline': f'{data["hours_ahead"]} hours ahead'
                        })

        
        except Exception as e:
            print(f"⚠️ Prediction error: {e}")
            results['failure_prediction'] = {'error': str(e)}
    
    # Add general recommendations if no specific issues
    if len(results['recommendations']) == 0:
        results['recommendations'].append({
            'type': 'INFO',
            'urgency': 'LOW',
            'message': 'System operating normally',
            'action': 'Continue routine monitoring'
        })
    
    # Detect anomaly/failure risk contradiction and add contextual note
    if (results.get('anomaly_detection') and results.get('failure_prediction')):
        anomaly_pct = results['anomaly_detection'].get('percentage', 0)
        failure_prob = results['failure_prediction'].get('current_state', {}).get('probability', 0)
        
        # If moderate-to-high anomalies (>20%) but low failure risk (<20%), likely model mismatch
        if anomaly_pct > 20 and failure_prob < 20:
            results['recommendations'].insert(0, {
                'type': 'MODEL_NOTE',
                'urgency': 'INFO',
                'message': f'Note: Moderate anomaly rate ({anomaly_pct:.0f}%) with low failure risk ({failure_prob:.1f}%)',
                'action': '💡 This suggests anomaly detector may need retraining on current operating conditions. Trust the Failure Risk % as your primary indicator.',
                'context': 'Anomaly detection is based on historical patterns. If conditions have changed, recalibration may be needed.'
            })
    
    # Convert all numpy types to Python native types for JSON serialization
    results = convert_to_serializable(results)
    
    return results


def get_risk_level(probability):
    """Get risk level from probability."""
    if probability >= 0.8:
        return 'CRITICAL'
    elif probability >= 0.6:
        return 'HIGH'
    elif probability >= 0.4:
        return 'MEDIUM'
    elif probability >= 0.2:
        return 'LOW'
    else:
        return 'MINIMAL'


@app.route('/status')
def status():
    """Check system status."""
    return jsonify({
        'status': 'online',
        'models_loaded': {
            'anomaly_detector': anomaly_detector is not None,
            'lstm_predictor': lstm_predictor is not None,
            'scaler': scaler is not None
        },
        'timestamp': datetime.now().isoformat()
    })


@app.route('/test-dashboard')
def test_dashboard():
    """Test dashboard functionality."""
    import os
    uploads_dir = app.config['UPLOAD_FOLDER']
    
    test_results = {
        'uploads_folder_exists': os.path.exists(uploads_dir),
        'uploads_folder_path': uploads_dir,
        'csv_files_count': 0,
        'recent_files': []
    }
    
    if os.path.exists(uploads_dir):
        csv_files = [f for f in os.listdir(uploads_dir) if f.endswith('.csv')]
        test_results['csv_files_count'] = len(csv_files)
        test_results['recent_files'] = sorted(csv_files, reverse=True)[:5]
    
    test_results['models'] = {
        'anomaly_detector': anomaly_detector is not None,
        'lstm_predictor': lstm_predictor is not None,
        'scaler': scaler is not None
    }
    
    return jsonify(test_results)


@app.errorhandler(413)
def too_large(e):
    """Handle file too large error."""
    return jsonify({'error': 'File too large. Maximum size is 16MB'}), 413


@app.errorhandler(500)
def internal_error(e):
    """Handle internal server error."""
    return jsonify({'error': 'Internal server error'}), 500


if __name__ == '__main__':
    # Load models on startup
    load_models()
    
    # Run app
    host = config['webapp']['host']
    port = config['webapp']['port']
    debug = config['webapp']['debug']
    
    print("\n" + "="*80)
    print("🚀 HVAC PREDICTIVE MAINTENANCE SYSTEM")
    print("="*80)
    print(f"\n🌐 Server running at: http://{host}:{port}")
    print("\n📋 Available endpoints:")
    print(f"  • Home: http://localhost:{port}/")
    print(f"  • Dashboard: http://localhost:{port}/dashboard  ⭐ NEW!")
    print(f"  • Upload: http://localhost:{port}/upload")
    print(f"  • Status: http://localhost:{port}/status")
    print("\n💡 Tip: Upload data first, then click 'Analyze Latest Data' on dashboard")
    print("\n" + "="*80 + "\n")
    
    app.run(host=host, port=port, debug=debug)
