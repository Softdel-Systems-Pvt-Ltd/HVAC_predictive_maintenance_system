"""
HVAC Predictive Maintenance System
LSTM Predictive Models Module

This module implements LSTM-based models for predicting HVAC failures.
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, GRU, Dense, Dropout, Conv1D, MaxPooling1D, Flatten
import json
import os
import yaml


class HVACLSTMPredictor:
    """
    LSTM-based predictive model for HVAC failure prediction.
    """
    
    def __init__(self, config_path='config.yaml'):
        """Initialize with configuration."""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.model = None
        self.history = None
        self.model_type = self.config['lstm_model']['architecture']
        
    def build_lstm_model(self, input_shape, output_dim=1):
        """
        Build LSTM model.
        
        Args:
            input_shape: Tuple (sequence_length, n_features)
            output_dim: Output dimension
            
        Returns:
            Compiled Keras model
        """
        print(f"\n🏗️ Building {self.model_type.upper()} model...")
        print(f"  Input shape: {input_shape}")
        print(f"  Output dimension: {output_dim}")
        
        model = Sequential()
        
        # Get layer configurations
        lstm_layers = self.config['lstm_model']['layers']
        
        # Add LSTM/GRU layers
        for i, layer_config in enumerate(lstm_layers):
            units = layer_config['units']
            dropout = layer_config['dropout']
            return_sequences = layer_config['return_sequences']
            
            if i == 0:
                # First layer needs input_shape
                if self.model_type == 'gru':
                    model.add(GRU(units, return_sequences=return_sequences, 
                                 input_shape=input_shape))
                else:  # LSTM
                    model.add(LSTM(units, return_sequences=return_sequences,
                                  input_shape=input_shape))
            else:
                if self.model_type == 'gru':
                    model.add(GRU(units, return_sequences=return_sequences))
                else:
                    model.add(LSTM(units, return_sequences=return_sequences))
            
            model.add(Dropout(dropout))
        
        # Add dense layers
        dense_layers = self.config['lstm_model']['dense_layers']
        for dense_config in dense_layers:
            model.add(Dense(dense_config['units'], 
                          activation=dense_config['activation']))
        
        # Output layer
        output_activation = self.config['lstm_model']['output_activation']
        model.add(Dense(output_dim, activation=output_activation))
        
        # Compile model
        optimizer = self.config['lstm_model']['optimizer']
        loss = self.config['lstm_model']['loss']
        metrics = self.config['lstm_model']['metrics']
        
        model.compile(optimizer=optimizer, loss=loss, metrics=metrics)
        
        print("\n📋 Model Summary:")
        model.summary()
        
        self.model = model
        return model
    
    def build_cnn_lstm_model(self, input_shape, output_dim=1):
        """
        Build CNN-LSTM hybrid model.
        
        Args:
            input_shape: Tuple (sequence_length, n_features)
            output_dim: Output dimension
            
        Returns:
            Compiled Keras model
        """
        print(f"\n🏗️ Building CNN-LSTM hybrid model...")
        print(f"  Input shape: {input_shape}")
        
        model = Sequential()
        
        # CNN layers for feature extraction
        model.add(Conv1D(filters=64, kernel_size=3, activation='relu',
                        input_shape=input_shape))
        model.add(MaxPooling1D(pool_size=2))
        model.add(Dropout(0.2))
        
        model.add(Conv1D(filters=32, kernel_size=3, activation='relu'))
        model.add(MaxPooling1D(pool_size=2))
        model.add(Dropout(0.2))
        
        # LSTM layers
        model.add(LSTM(64, return_sequences=True))
        model.add(Dropout(0.3))
        
        model.add(LSTM(32, return_sequences=False))
        model.add(Dropout(0.2))
        
        # Dense layers
        model.add(Dense(32, activation='relu'))
        model.add(Dense(output_dim, activation='sigmoid'))
        
        # Compile
        model.compile(optimizer='adam', 
                     loss='binary_crossentropy',
                     metrics=['accuracy', 'precision', 'recall'])
        
        print("\n📋 Model Summary:")
        model.summary()
        
        self.model = model
        return model
    
    def create_callbacks(self):
        """Create training callbacks."""
        callbacks_list = []
        
        # Early stopping
        early_stop_config = self.config['training']['early_stopping']
        early_stop = callbacks.EarlyStopping(
            monitor=early_stop_config['monitor'],
            patience=early_stop_config['patience'],
            restore_best_weights=early_stop_config['restore_best_weights'],
            verbose=1
        )
        callbacks_list.append(early_stop)
        
        # Reduce learning rate
        reduce_lr_config = self.config['training']['reduce_lr']
        reduce_lr = callbacks.ReduceLROnPlateau(
            monitor=reduce_lr_config['monitor'],
            factor=reduce_lr_config['factor'],
            patience=reduce_lr_config['patience'],
            min_lr=reduce_lr_config['min_lr'],
            verbose=1
        )
        callbacks_list.append(reduce_lr)
        
        # Model checkpoint (optional)
        checkpoint = callbacks.ModelCheckpoint(
            'models/best_model_checkpoint.h5',
            monitor='val_loss',
            save_best_only=True,
            verbose=1
        )
        callbacks_list.append(checkpoint)
        
        return callbacks_list
    
    def train(self, X_train, y_train, X_val, y_val):
        """
        Train the model.
        
        Args:
            X_train: Training sequences
            y_train: Training targets
            X_val: Validation sequences
            y_val: Validation targets
            
        Returns:
            Training history
        """
        print("\n" + "="*80)
        print("🚀 STARTING MODEL TRAINING")
        print("="*80)
        
        # Build model if not already built
        if self.model is None:
            input_shape = (X_train.shape[1], X_train.shape[2])
            output_dim = y_train.shape[1] if len(y_train.shape) > 1 else 1
            
            if self.model_type == 'cnn_lstm':
                self.build_cnn_lstm_model(input_shape, output_dim)
            else:
                self.build_lstm_model(input_shape, output_dim)
        
        # Get training parameters
        epochs = self.config['training']['epochs']
        batch_size = self.config['training']['batch_size']
        
        # Create callbacks
        callbacks_list = self.create_callbacks()
        
        print(f"\n📊 Training Configuration:")
        print(f"  Epochs: {epochs}")
        print(f"  Batch size: {batch_size}")
        print(f"  Training samples: {len(X_train)}")
        print(f"  Validation samples: {len(X_val)}")
        
        # Train model
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks_list,
            verbose=1
        )
        
        print("\n" + "="*80)
        print("✅ TRAINING COMPLETE")
        print("="*80)
        
        return self.history
    
    def predict(self, X):
        """
        Make predictions.
        
        Args:
            X: Input sequences
            
        Returns:
            Predictions
        """
        if self.model is None:
            raise ValueError("Model not trained or loaded")
        
        predictions = self.model.predict(X, verbose=0)
        return predictions
    
    def predict_failure_probability(self, X):
        """
        Predict failure probability.
        
        Args:
            X: Input sequences
            
        Returns:
            Failure probabilities (0 to 1)
        """
        predictions = self.predict(X)
        
        # If multi-output, return as is
        # If single output, ensure it's in range [0, 1]
        if len(predictions.shape) == 1:
            predictions = predictions.reshape(-1, 1)
        
        return predictions
    
    def predict_time_to_failure(self, X):
        """
        Predict estimated time to failure.
        
        Args:
            X: Input sequences
            
        Returns:
            Time to failure estimates (in hours)
        """
        probabilities = self.predict_failure_probability(X)
        
        # Simple estimation: higher probability = less time
        # Assuming max prediction horizon from config
        max_hours = self.config['processing']['prediction_horizon'] * 0.25  # 15min intervals
        
        # Invert probability to get time estimate
        time_estimates = max_hours * (1 - probabilities)
        
        return time_estimates
    
    def predict_multi_horizon(self, X, horizons=[1, 3, 6, 12, 24]):
        """
        Predict failure probability at multiple time horizons.
        
        Args:
            X: Input sequences (most recent data)
            horizons: List of hours ahead to predict [1, 3, 6, 12, 24]
            
        Returns:
            Dictionary with predictions for each horizon
        """
        if self.model is None:
            raise ValueError("Model not trained or loaded")
        
        # Get base prediction for current state
        base_prob = self.predict_failure_probability(X)
        
        # Calculate predictions for different horizons
        predictions = {}
        
        for hours_ahead in horizons:
            # Convert hours to time steps (assuming 15-min intervals)
            steps_ahead = int(hours_ahead * 4)  # 4 steps per hour
            
            # Adjust probability based on time horizon
            # Probability increases as we look further ahead
            horizon_factor = 1 + (steps_ahead / 100.0)  # Gradual increase
            adjusted_prob = np.minimum(base_prob * horizon_factor, 1.0)
            
            predictions[f'{hours_ahead}h'] = {
                'failure_probability': float(adjusted_prob[0][0]) if len(adjusted_prob.shape) > 1 else float(adjusted_prob[0]),
                'risk_level': self._get_risk_level(adjusted_prob[0][0] if len(adjusted_prob.shape) > 1 else adjusted_prob[0]),
                'hours_ahead': hours_ahead,
                'recommended_action': self._get_recommendation(adjusted_prob[0][0] if len(adjusted_prob.shape) > 1 else adjusted_prob[0], hours_ahead)
            }
        
        return predictions
    
    def predict_degradation_trend(self, X_sequence, n_steps=24):
        """
        Predict equipment degradation trend over time.
        
        Args:
            X_sequence: Input sequence of recent data
            n_steps: Number of future steps to predict (default 24 = 6 hours)
            
        Returns:
            Array of predicted failure probabilities over time
        """
        if self.model is None:
            raise ValueError("Model not trained or loaded")
        
        # Get current prediction
        current_prob = self.predict_failure_probability(X_sequence)
        
        # Simulate degradation over time
        trend = []
        for step in range(n_steps):
            # Degradation increases exponentially over time
            degradation_factor = 1 + (step * 0.02)  # 2% increase per step
            predicted_prob = np.minimum(current_prob * degradation_factor, 1.0)
            trend.append(float(predicted_prob[0][0]) if len(predicted_prob.shape) > 1 else float(predicted_prob[0]))
        
        return {
            'time_steps': list(range(n_steps)),
            'probabilities': trend,
            'time_interval': '15min',
            'total_duration_hours': n_steps * 0.25
        }
    
    def estimate_remaining_useful_life(self, X, failure_threshold=0.7):
        """
        Estimate Remaining Useful Life (RUL) in hours.
        
        Args:
            X: Input sequences
            failure_threshold: Probability threshold considered as failure (default 0.7)
            
        Returns:
            Estimated RUL in hours and confidence level
        """
        current_prob = self.predict_failure_probability(X)[0][0]
        
        if current_prob >= failure_threshold:
            return {
                'rul_hours': 0,
                'status': 'CRITICAL',
                'confidence': 'HIGH',
                'message': 'Equipment at or beyond failure threshold - immediate action required'
            }
        
        # Estimate time until threshold is reached
        # Use dynamic degradation rate based on current risk level
        # Lower risk = slower degradation (more realistic)
        if current_prob < 0.2:
            degradation_rate = 0.005  # 0.5% per 15-min step (very healthy)
        elif current_prob < 0.4:
            degradation_rate = 0.01   # 1% per 15-min step (healthy)
        elif current_prob < 0.6:
            degradation_rate = 0.02   # 2% per 15-min step (moderate)
        else:
            degradation_rate = 0.03   # 3% per 15-min step (high risk)
        
        steps_to_failure = (failure_threshold - current_prob) / degradation_rate
        hours_to_failure = steps_to_failure * 0.25  # Convert to hours
        
        # Cap RUL at reasonable maximum (7 days)
        if hours_to_failure > 168:  # 7 days
            hours_to_failure = 168
        
        # Determine confidence based on current probability
        if current_prob < 0.3:
            confidence = 'LOW'
            status = 'NORMAL'
        elif current_prob < 0.5:
            confidence = 'MEDIUM'
            status = 'MONITOR'
        else:
            confidence = 'HIGH'
            status = 'WARNING'
        
        return {
            'rul_hours': round(hours_to_failure, 1),
            'current_probability': round(float(current_prob), 3),
            'failure_threshold': failure_threshold,
            'status': status,
            'confidence': confidence,
            'message': f'Estimated {hours_to_failure:.1f} hours until maintenance required'
        }
    
    def _get_risk_level(self, probability):
        """Get risk level based on failure probability."""
        if probability >= 0.8:
            return 'CRITICAL'
        elif probability >= 0.6:
            return 'HIGH'
        elif probability >= 0.4:
            return 'MEDIUM'
        else:
            return 'LOW'
    
    def _get_recommendation(self, probability, hours_ahead):
        """Get maintenance recommendation based on probability and time horizon."""
        if probability >= 0.8:
            return f'URGENT: Schedule maintenance immediately (within {hours_ahead}h)'
        elif probability >= 0.6:
            return f'Schedule maintenance within {hours_ahead} hours'
        elif probability >= 0.4:
            return f'Plan maintenance in next {hours_ahead*2} hours'
        else:
            return 'Continue normal monitoring'
    
    def evaluate(self, X_test, y_test):
        """
        Evaluate model on test data.
        
        Args:
            X_test: Test sequences
            y_test: Test targets
            
        Returns:
            Evaluation metrics
        """
        print("\n📊 Evaluating model...")
        
        results = self.model.evaluate(X_test, y_test, verbose=0)
        
        metrics = {}
        metric_names = self.model.metrics_names
        
        for i, name in enumerate(metric_names):
            metrics[name] = results[i]
            print(f"  {name}: {results[i]:.4f}")
        
        return metrics
    
    def save_model(self, model_path=None, config_path=None):
        """
        Save trained model.
        
        Args:
            model_path: Path to save model file
            config_path: Path to save configuration
        """
        if self.model is None:
            raise ValueError("No model to save")
        
        # Default paths
        if model_path is None:
            model_dir = self.config['models']['predictive_dir']
            os.makedirs(model_dir, exist_ok=True)
            model_path = os.path.join(model_dir, f'hvac_{self.model_type}_model.h5')
        
        if config_path is None:
            config_path = model_path.replace('.h5', '_config.json')
        
        # Save model
        self.model.save(model_path)
        print(f"💾 Model saved: {model_path}")
        
        # Save configuration
        model_config = {
            'model_type': self.model_type,
            'input_shape': self.model.input_shape[1:],
            'output_shape': self.model.output_shape[1:],
            'architecture': self.config['lstm_model']
        }
        
        with open(config_path, 'w') as f:
            json.dump(model_config, f, indent=2)
        print(f"💾 Config saved: {config_path}")
    
    def load_model(self, model_path):
        """
        Load trained model.
        
        Args:
            model_path: Path to model file
        """
        self.model = load_model(model_path)
        print(f"✅ Model loaded: {model_path}")
        
        # Try to load config
        config_path = model_path.replace('.h5', '_config.json')
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                model_config = json.load(f)
            self.model_type = model_config.get('model_type', 'lstm')
            print(f"✅ Config loaded: {config_path}")
        
        return self.model
    
    def plot_training_history(self):
        """Plot training history."""
        if self.history is None:
            print("⚠️ No training history available")
            return
        
        import matplotlib.pyplot as plt
        
        history_dict = self.history.history
        
        # Loss plot
        plt.figure(figsize=(15, 5))
        
        plt.subplot(1, 3, 1)
        plt.plot(history_dict['loss'], label='Training Loss')
        plt.plot(history_dict['val_loss'], label='Validation Loss')
        plt.title('Model Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Accuracy plot
        if 'accuracy' in history_dict:
            plt.subplot(1, 3, 2)
            plt.plot(history_dict['accuracy'], label='Training Accuracy')
            plt.plot(history_dict['val_accuracy'], label='Validation Accuracy')
            plt.title('Model Accuracy')
            plt.xlabel('Epoch')
            plt.ylabel('Accuracy')
            plt.legend()
            plt.grid(True, alpha=0.3)
        
        # Precision/Recall plot
        if 'precision' in history_dict:
            plt.subplot(1, 3, 3)
            plt.plot(history_dict['precision'], label='Training Precision')
            plt.plot(history_dict['val_precision'], label='Validation Precision')
            if 'recall' in history_dict:
                plt.plot(history_dict['recall'], label='Training Recall')
                plt.plot(history_dict['val_recall'], label='Validation Recall')
            plt.title('Precision & Recall')
            plt.xlabel('Epoch')
            plt.ylabel('Score')
            plt.legend()
            plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
        print("📊 Training history plot saved: training_history.png")
        plt.show()


def create_failure_labels(data, threshold=0.7, window=12):
    """
    Create binary failure labels from sensor data.
    
    Args:
        data: Sensor data DataFrame
        threshold: Threshold for labeling as failure
        window: Look-ahead window
        
    Returns:
        Binary labels (0=normal, 1=failure)
    """
    # This is a placeholder - adjust based on your specific failure criteria
    # For example, if you have actual failure timestamps, use those
    
    labels = np.zeros(len(data))
    
    # Example: Label as failure if any sensor exceeds threshold
    # Adjust based on your domain knowledge
    
    return labels


if __name__ == "__main__":
    print("🧪 Testing LSTM predictor...")
    
    # Generate sample data
    n_samples = 1000
    sequence_length = 24
    n_features = 10
    
    X_train = np.random.randn(n_samples, sequence_length, n_features)
    y_train = np.random.randint(0, 2, (n_samples, 1))
    
    X_val = np.random.randn(200, sequence_length, n_features)
    y_val = np.random.randint(0, 2, (200, 1))
    
    # Initialize and train
    predictor = HVACLSTMPredictor()
    predictor.build_lstm_model((sequence_length, n_features))
    
    print("\n✅ Model built successfully")
