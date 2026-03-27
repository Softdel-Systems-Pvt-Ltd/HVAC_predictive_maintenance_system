import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np

def build_lstm_forecasting_model(input_shape, forecast_horizon=12, output_dim=1):
    """
    Build LSTM model for time series forecasting of HVAC failures
    
    Args:
        input_shape: Tuple (sequence_length, n_features)
        forecast_horizon: Number of time steps to forecast into the future
        output_dim: Number of output variables (1 for single failure, 3 for sensor failures)
    
    Returns:
        Compiled Keras model
    """
    model = models.Sequential([
        layers.InputLayer(input_shape=input_shape),
        
        # First LSTM layer with return sequences
        layers.LSTM(128, return_sequences=True, activation='tanh'),
        layers.Dropout(0.3),
        
        # Second LSTM layer
        layers.LSTM(64, return_sequences=False, activation='tanh'),
        layers.Dropout(0.2),
        
        # Dense layers for prediction
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(32, activation='relu'),
        
        # Output layer for forecast horizon
        layers.Dense(forecast_horizon * output_dim, activation='sigmoid'),
        layers.Reshape((forecast_horizon, output_dim))
    ])
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.Precision(), tf.keras.metrics.Recall()]
    )
    
    return model


def build_gru_forecasting_model(input_shape, forecast_horizon=12, output_dim=1):
    """
    Build GRU model for time series forecasting (lighter alternative to LSTM)
    
    Args:
        input_shape: Tuple (sequence_length, n_features)
        forecast_horizon: Number of time steps to forecast into the future
        output_dim: Number of output variables
    
    Returns:
        Compiled Keras model
    """
    model = models.Sequential([
        layers.InputLayer(input_shape=input_shape),
        
        # GRU layers
        layers.GRU(128, return_sequences=True, activation='tanh'),
        layers.Dropout(0.3),
        layers.GRU(64, return_sequences=False, activation='tanh'),
        layers.Dropout(0.2),
        
        # Dense layers
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(32, activation='relu'),
        
        # Output layer
        layers.Dense(forecast_horizon * output_dim, activation='sigmoid'),
        layers.Reshape((forecast_horizon, output_dim))
    ])
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.Precision(), tf.keras.metrics.Recall()]
    )
    
    return model


def build_cnn_lstm_forecasting_model(input_shape, forecast_horizon=12, output_dim=1):
    """
    Build CNN-LSTM hybrid model for pattern detection + temporal forecasting
    
    Args:
        input_shape: Tuple (sequence_length, n_features)
        forecast_horizon: Number of time steps to forecast into the future
        output_dim: Number of output variables
    
    Returns:
        Compiled Keras model
    """
    model = models.Sequential([
        layers.InputLayer(input_shape=input_shape),
        
        # CNN layers for feature extraction
        layers.Conv1D(filters=64, kernel_size=3, activation='relu', padding='same'),
        layers.MaxPooling1D(pool_size=2),
        layers.Conv1D(filters=32, kernel_size=3, activation='relu', padding='same'),
        
        # LSTM layers for temporal modeling
        layers.LSTM(64, return_sequences=True, activation='tanh'),
        layers.Dropout(0.3),
        layers.LSTM(32, return_sequences=False, activation='tanh'),
        layers.Dropout(0.2),
        
        # Dense layers
        layers.Dense(32, activation='relu'),
        
        # Output layer
        layers.Dense(forecast_horizon * output_dim, activation='sigmoid'),
        layers.Reshape((forecast_horizon, output_dim))
    ])
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.Precision(), tf.keras.metrics.Recall()]
    )
    
    return model


def train_forecasting_model(model, X_train, y_train, X_val, y_val, 
                           epochs=50, batch_size=32, early_stopping_patience=10):
    """
    Train forecasting model with early stopping and learning rate reduction
    
    Args:
        model: Compiled Keras model
        X_train, y_train: Training sequences and labels
        X_val, y_val: Validation sequences and labels
        epochs: Maximum number of training epochs
        batch_size: Batch size for training
        early_stopping_patience: Patience for early stopping
    
    Returns:
        Trained model and training history
    """
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=early_stopping_patience,
            restore_best_weights=True,
            verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1
        )
    ]
    
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1
    )
    
    return model, history


def predict_future_failures(model, X_input, scaler=None):
    """
    Predict future failures for given input sequences
    
    Args:
        model: Trained forecasting model
        X_input: Input sequences (batch_size, sequence_length, n_features)
        scaler: Optional scaler for inverse transformation
    
    Returns:
        Predictions array (batch_size, forecast_horizon, output_dim)
    """
    predictions = model.predict(X_input)
    return predictions


def calculate_time_to_failure(predictions, threshold=0.5, time_step_minutes=5):
    """
    Calculate estimated time to failure based on predictions
    
    Args:
        predictions: Model predictions (forecast_horizon, output_dim)
        threshold: Probability threshold for failure detection
        time_step_minutes: Minutes between each time step
    
    Returns:
        Dictionary with time to failure estimates
    """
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
                'time_to_failure_minutes': time_to_failure,
                'time_to_failure_hours': time_to_failure / 60,
                'failure_probability': float(max_probability),
                'failure_step': int(first_failure_step)
            }
        else:
            results[f'output_{output_idx}'] = {
                'time_to_failure_minutes': None,
                'time_to_failure_hours': None,
                'failure_probability': float(np.max(failure_probs)),
                'failure_step': None,
                'status': 'No failure predicted in forecast horizon'
            }
    
    return results


def evaluate_forecasting_model(model, X_test, y_test):
    """
    Evaluate forecasting model performance
    
    Args:
        model: Trained model
        X_test: Test sequences
        y_test: Test labels
    
    Returns:
        Dictionary with evaluation metrics
    """
    loss, accuracy, precision, recall = model.evaluate(X_test, y_test, verbose=0)
    
    # Calculate F1 score
    if precision + recall > 0:
        f1_score = 2 * (precision * recall) / (precision + recall)
    else:
        f1_score = 0.0
    
    results = {
        'loss': float(loss),
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1_score': float(f1_score)
    }
    
    return results
