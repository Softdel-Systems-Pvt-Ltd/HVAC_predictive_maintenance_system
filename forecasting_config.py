"""
Configuration file for forecasting models

Modify these parameters to customize the forecasting behavior
"""

# ============================================================================
# DATA CONFIGURATION
# ============================================================================

# Path to training data
DATA_PATH = 'hvac_large_dataset.csv'

# Directory to save models
MODELS_DIR = 'models'

# Directory to save visualizations
VISUALIZATIONS_DIR = 'visualizations'

# ============================================================================
# TIME SERIES CONFIGURATION
# ============================================================================

# Number of past time steps to use as input (default: 48 = 4 hours)
# Increase for models that need more historical context
# Decrease for faster training and prediction
SEQUENCE_LENGTH = 48

# Number of future time steps to predict (default: 12 = 1 hour)
# Increase to predict further ahead (but may reduce accuracy)
# Decrease for more accurate short-term predictions
FORECAST_HORIZON = 12

# Time interval between readings in minutes (default: 5)
TIME_STEP_MINUTES = 5

# ============================================================================
# TRAINING CONFIGURATION
# ============================================================================

# Maximum number of training epochs
# More epochs = better training but longer time
EPOCHS = 50

# Batch size for training
# Larger batch = faster but more memory
# Smaller batch = slower but less memory
BATCH_SIZE = 32

# Early stopping patience (epochs without improvement)
EARLY_STOPPING_PATIENCE = 10

# Learning rate reduction patience
LR_REDUCTION_PATIENCE = 5

# Initial learning rate
LEARNING_RATE = 0.001

# Minimum learning rate
MIN_LEARNING_RATE = 1e-6

# ============================================================================
# DATA SPLIT CONFIGURATION
# ============================================================================

# Test set size (proportion of total data)
TEST_SIZE = 0.2

# Validation set size (proportion of training data)
VAL_SIZE = 0.1

# Random seed for reproducibility
RANDOM_SEED = 42

# ============================================================================
# MODEL ARCHITECTURE CONFIGURATION
# ============================================================================

# LSTM Configuration
LSTM_CONFIG = {
    'units_layer1': 128,
    'units_layer2': 64,
    'dropout_rate1': 0.3,
    'dropout_rate2': 0.2,
    'dense_units1': 64,
    'dense_units2': 32
}

# GRU Configuration
GRU_CONFIG = {
    'units_layer1': 128,
    'units_layer2': 64,
    'dropout_rate1': 0.3,
    'dropout_rate2': 0.2,
    'dense_units1': 64,
    'dense_units2': 32
}

# CNN-LSTM Configuration
CNN_LSTM_CONFIG = {
    'cnn_filters1': 64,
    'cnn_filters2': 32,
    'cnn_kernel_size': 3,
    'pool_size': 2,
    'lstm_units1': 64,
    'lstm_units2': 32,
    'dropout_rate1': 0.3,
    'dropout_rate2': 0.2,
    'dense_units': 32
}

# ============================================================================
# FEATURE CONFIGURATION
# ============================================================================

# Sensor-level features
SENSOR_FEATURES = [
    'sensor_temp',
    'sensor_pressure',
    'sensor_humidity'
]

# Sensor-level labels
SENSOR_LABELS = [
    'sensor_temp_failure',
    'sensor_pressure_failure',
    'sensor_humidity_failure'
]

# Equipment-level features
EQUIPMENT_FEATURES = SENSOR_FEATURES + [
    'runtime_hours',
    'load_factor'
]

# Equipment-level label
EQUIPMENT_LABEL = 'equipment_failure'

# System-level features
SYSTEM_FEATURES = EQUIPMENT_FEATURES + [
    'zone_temp_avg',
    'zone_humidity_avg'
]

# System-level label
SYSTEM_LABEL = 'hvac_failure'

# ============================================================================
# PREDICTION CONFIGURATION
# ============================================================================

# Failure probability threshold (0.0 - 1.0)
# Higher = fewer false alarms but may miss some failures
# Lower = catch more failures but more false alarms
FAILURE_THRESHOLD = 0.5

# Urgency thresholds (in hours)
URGENCY_THRESHOLDS = {
    'CRITICAL': 1.0,    # Less than 1 hour
    'HIGH': 2.0,        # 1-2 hours
    'MEDIUM': 4.0,      # 2-4 hours
    'LOW': float('inf') # More than 4 hours
}

# Monitoring threshold (probability without predicted failure)
MONITORING_THRESHOLD = 0.3

# ============================================================================
# VISUALIZATION CONFIGURATION
# ============================================================================

# Figure size for plots
FIGURE_SIZE = (12, 8)

# DPI for saved figures
FIGURE_DPI = 300

# Plot style
PLOT_STYLE = 'default'  # Options: 'default', 'seaborn', 'ggplot'

# Color scheme
COLORS = {
    'prediction': '#3498db',
    'actual': '#2ecc71',
    'threshold': '#e74c3c',
    'warning': '#f39c12'
}

# ============================================================================
# LOGGING CONFIGURATION
# ============================================================================

# Verbosity level (0=silent, 1=progress bar, 2=one line per epoch)
TRAINING_VERBOSE = 1

# Save training history
SAVE_HISTORY = True

# Save model checkpoints
SAVE_CHECKPOINTS = True

# ============================================================================
# PRODUCTION CONFIGURATION
# ============================================================================

# Enable model versioning
MODEL_VERSIONING = True

# Model version format
VERSION_FORMAT = '%Y%m%d_%H%M%S'

# Enable model metrics logging
LOG_METRICS = True

# Metrics file format
METRICS_FORMAT = 'json'  # Options: 'json', 'csv'

# ============================================================================
# ADVANCED CONFIGURATION
# ============================================================================

# Use mixed precision training (faster on supported GPUs)
USE_MIXED_PRECISION = False

# Enable data augmentation
USE_DATA_AUGMENTATION = False

# Data augmentation noise level
AUGMENTATION_NOISE = 0.01

# Enable feature engineering
USE_FEATURE_ENGINEERING = False

# Features to add (if USE_FEATURE_ENGINEERING is True)
ENGINEERED_FEATURES = [
    'rolling_mean',
    'rolling_std',
    'delta',
    'time_features'
]

# Rolling window size for feature engineering
ROLLING_WINDOW = 10

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def get_time_window_description(sequence_length=None, forecast_horizon=None):
    """Get human-readable description of time windows"""
    seq_len = sequence_length or SEQUENCE_LENGTH
    forecast = forecast_horizon or FORECAST_HORIZON
    
    input_minutes = seq_len * TIME_STEP_MINUTES
    output_minutes = forecast * TIME_STEP_MINUTES
    
    return {
        'input_minutes': input_minutes,
        'input_hours': input_minutes / 60,
        'output_minutes': output_minutes,
        'output_hours': output_minutes / 60
    }


def print_config():
    """Print current configuration"""
    print("=" * 80)
    print("FORECASTING CONFIGURATION")
    print("=" * 80)
    
    time_info = get_time_window_description()
    
    print(f"\nData:")
    print(f"  Path: {DATA_PATH}")
    print(f"  Models Directory: {MODELS_DIR}")
    
    print(f"\nTime Series:")
    print(f"  Sequence Length: {SEQUENCE_LENGTH} steps ({time_info['input_minutes']:.0f} min / {time_info['input_hours']:.1f} hrs)")
    print(f"  Forecast Horizon: {FORECAST_HORIZON} steps ({time_info['output_minutes']:.0f} min / {time_info['output_hours']:.1f} hrs)")
    print(f"  Time Step: {TIME_STEP_MINUTES} minutes")
    
    print(f"\nTraining:")
    print(f"  Epochs: {EPOCHS}")
    print(f"  Batch Size: {BATCH_SIZE}")
    print(f"  Learning Rate: {LEARNING_RATE}")
    print(f"  Early Stopping Patience: {EARLY_STOPPING_PATIENCE}")
    
    print(f"\nData Split:")
    print(f"  Test Size: {TEST_SIZE * 100:.0f}%")
    print(f"  Validation Size: {VAL_SIZE * 100:.0f}%")
    
    print(f"\nPrediction:")
    print(f"  Failure Threshold: {FAILURE_THRESHOLD}")
    print(f"  Urgency Thresholds: {URGENCY_THRESHOLDS}")
    
    print("=" * 80)


if __name__ == '__main__':
    print_config()
