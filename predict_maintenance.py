"""
Predictive Maintenance Script

Use trained forecasting models to predict future HVAC failures and
recommend maintenance actions.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from tensorflow.keras.models import load_model
from forecasting_data_processing import prepare_real_time_forecast
from forecasting_model import predict_future_failures, calculate_time_to_failure


class PredictiveMaintenanceSystem:
    """System for predictive maintenance using forecasting models"""
    
    def __init__(self, models_dir='models'):
        """Initialize the predictive maintenance system"""
        self.models_dir = models_dir
        self.models = {}
        self.scalers = {}
        self.configs = {}
        
        # Load all available forecasting models
        self._load_models()
    
    def _load_models(self):
        """Load all trained forecasting models and scalers"""
        model_types = ['sensor', 'equipment', 'system']
        
        for model_type in model_types:
            model_path = os.path.join(self.models_dir, f'forecast_{model_type}.h5')
            scaler_path = os.path.join(self.models_dir, f'forecast_scaler_{model_type}.pkl')
            config_path = os.path.join(self.models_dir, f'forecast_{model_type}_config.json')
            
            if os.path.exists(model_path) and os.path.exists(scaler_path):
                try:
                    self.models[model_type] = load_model(model_path)
                    self.scalers[model_type] = joblib.load(scaler_path)
                    
                    if os.path.exists(config_path):
                        with open(config_path, 'r') as f:
                            self.configs[model_type] = json.load(f)
                    
                    print(f"✓ Loaded {model_type} forecasting model")
                except Exception as e:
                    print(f"✗ Failed to load {model_type} model: {e}")
            else:
                print(f"⚠ {model_type} forecasting model not found")
    
    def predict_from_recent_data(self, recent_data, model_type='system'):
        """
        Predict future failures from recent sensor data
        
        Args:
            recent_data: DataFrame with recent observations
            model_type: 'sensor', 'equipment', or 'system'
        
        Returns:
            Dictionary with predictions and maintenance recommendations
        """
        if model_type not in self.models:
            return {'error': f'{model_type} model not available'}
        
        config = self.configs.get(model_type, {})
        sequence_length = config.get('sequence_length', 24)
        forecast_horizon = config.get('forecast_horizon', 12)
        features = config.get('features', [])
        
        # Prepare input sequence
        try:
            recent_data_features = recent_data[features]
            X = prepare_real_time_forecast(
                recent_data_features,
                self.scalers[model_type],
                sequence_length
            )
        except Exception as e:
            return {'error': f'Failed to prepare data: {e}'}
        
        # Make prediction
        predictions = predict_future_failures(self.models[model_type], X)
        predictions = predictions[0]  # Remove batch dimension
        
        # Calculate time to failure
        time_to_failure_info = calculate_time_to_failure(predictions, threshold=0.5)
        
        # Generate maintenance recommendations
        recommendations = self._generate_recommendations(
            predictions, time_to_failure_info, model_type, forecast_horizon
        )
        
        return {
            'model_type': model_type,
            'forecast_horizon_minutes': forecast_horizon * 5,
            'predictions': predictions.tolist(),
            'time_to_failure': time_to_failure_info,
            'recommendations': recommendations,
            'timestamp': datetime.now().isoformat()
        }
    
    def _generate_recommendations(self, predictions, time_to_failure_info, 
                                 model_type, forecast_horizon):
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
                    action = 'Immediate maintenance required'
                elif time_hours < 2:
                    urgency = 'HIGH'
                    action = 'Schedule maintenance within 1 hour'
                elif time_hours < 4:
                    urgency = 'MEDIUM'
                    action = 'Schedule maintenance within 4 hours'
                else:
                    urgency = 'LOW'
                    action = 'Monitor and schedule preventive maintenance'
                
                # Specific recommendations based on model type
                if model_type == 'sensor':
                    component = self._get_sensor_component(output_key)
                    recommendation = {
                        'component': component,
                        'urgency': urgency,
                        'time_to_failure_hours': round(time_hours, 2),
                        'failure_probability': round(probability, 3),
                        'action': action,
                        'details': f'Check {component} sensor for degradation or calibration issues'
                    }
                elif model_type == 'equipment':
                    recommendation = {
                        'component': 'HVAC Equipment',
                        'urgency': urgency,
                        'time_to_failure_hours': round(time_hours, 2),
                        'failure_probability': round(probability, 3),
                        'action': action,
                        'details': 'Inspect compressor, fans, and mechanical components'
                    }
                else:  # system
                    recommendation = {
                        'component': 'HVAC System',
                        'urgency': urgency,
                        'time_to_failure_hours': round(time_hours, 2),
                        'failure_probability': round(probability, 3),
                        'action': action,
                        'details': 'Full system diagnostic required. Check all subsystems.'
                    }
                
                recommendations.append(recommendation)
            else:
                # No immediate failure predicted
                max_prob = info.get('failure_probability', 0)
                if max_prob > 0.3:
                    component = self._get_component_name(model_type, output_key)
                    recommendations.append({
                        'component': component,
                        'urgency': 'MONITORING',
                        'time_to_failure_hours': None,
                        'failure_probability': round(max_prob, 3),
                        'action': 'Continue monitoring',
                        'details': f'Elevated probability ({max_prob:.1%}) detected. Monitor closely.'
                    })
        
        # If no recommendations, system is healthy
        if not recommendations:
            recommendations.append({
                'component': f'{model_type.upper()} System',
                'urgency': 'HEALTHY',
                'time_to_failure_hours': None,
                'failure_probability': 0.0,
                'action': 'No maintenance required',
                'details': 'System operating normally within forecast horizon'
            })
        
        return recommendations
    
    def _get_sensor_component(self, output_key):
        """Map output key to sensor component name"""
        mapping = {
            'output_0': 'Temperature Sensor',
            'output_1': 'Pressure Sensor',
            'output_2': 'Humidity Sensor'
        }
        return mapping.get(output_key, 'Unknown Sensor')
    
    def _get_component_name(self, model_type, output_key):
        """Get component name based on model type and output"""
        if model_type == 'sensor':
            return self._get_sensor_component(output_key)
        elif model_type == 'equipment':
            return 'HVAC Equipment'
        else:
            return 'HVAC System'
    
    def predict_from_csv(self, csv_path, model_type='system', n_samples=5):
        """
        Make predictions from CSV file with historical data
        
        Args:
            csv_path: Path to CSV file
            model_type: Type of model to use
            n_samples: Number of recent sequences to use for prediction
        
        Returns:
            List of prediction results
        """
        data = pd.read_csv(csv_path)
        
        if 'timestamp' in data.columns:
            data['timestamp'] = pd.to_datetime(data['timestamp'])
            data = data.sort_values('timestamp').reset_index(drop=True)
        
        config = self.configs.get(model_type, {})
        sequence_length = config.get('sequence_length', 24)
        
        results = []
        
        # Make predictions from multiple recent sequences
        for i in range(min(n_samples, len(data) // sequence_length)):
            start_idx = -(i + 1) * sequence_length
            end_idx = -i * sequence_length if i > 0 else None
            
            recent_data = data.iloc[start_idx:end_idx]
            
            result = self.predict_from_recent_data(recent_data, model_type)
            results.append(result)
        
        return results


def main():
    """Main function for command-line usage"""
    import argparse
    
    parser = argparse.ArgumentParser(description='HVAC Predictive Maintenance System')
    parser.add_argument('--csv', type=str, default='hvac_large_dataset.csv',
                       help='Path to CSV file with sensor data')
    parser.add_argument('--model', type=str, default='system',
                       choices=['sensor', 'equipment', 'system'],
                       help='Type of forecasting model to use')
    parser.add_argument('--samples', type=int, default=1,
                       help='Number of predictions to make')
    
    args = parser.parse_args()
    
    # Initialize system
    print("Initializing Predictive Maintenance System...")
    pms = PredictiveMaintenanceSystem()
    
    # Make predictions
    print(f"\nMaking predictions using {args.model} model...")
    results = pms.predict_from_csv(args.csv, args.model, args.samples)
    
    # Display results
    for idx, result in enumerate(results):
        print(f"\n{'=' * 80}")
        print(f"PREDICTION #{idx + 1}")
        print(f"{'=' * 80}")
        
        if 'error' in result:
            print(f"Error: {result['error']}")
            continue
        
        print(f"Model: {result['model_type'].upper()}")
        print(f"Forecast Horizon: {result['forecast_horizon_minutes']} minutes")
        print(f"\nMAINTENANCE RECOMMENDATIONS:")
        print("-" * 80)
        
        for rec in result['recommendations']:
            print(f"\n  Component: {rec['component']}")
            print(f"  Urgency: {rec['urgency']}")
            if rec['time_to_failure_hours']:
                print(f"  Time to Failure: {rec['time_to_failure_hours']:.2f} hours")
            print(f"  Failure Probability: {rec['failure_probability']:.1%}")
            print(f"  Action: {rec['action']}")
            print(f"  Details: {rec['details']}")
    
    print(f"\n{'=' * 80}")


if __name__ == '__main__':
    main()
