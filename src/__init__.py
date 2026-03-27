"""
HVAC Predictive Maintenance System
Main Package

This package provides comprehensive predictive maintenance capabilities
for HVAC systems including anomaly detection and failure prediction.

Modules:
    data_processor: Data loading, preprocessing, and feature engineering
    anomaly_detector: Multi-algorithm anomaly detection
    lstm_predictor: LSTM-based failure prediction models

Example:
    >>> from src.data_processor import HVACDataProcessor
    >>> processor = HVACDataProcessor()
    >>> df = processor.load_data()
"""

__version__ = '1.0.0'
__author__ = 'HVAC Predictive Maintenance Team'
__email__ = 'support@hvac-predictive.com'

# Import main classes for easy access
from .data_processor import HVACDataProcessor
from .anomaly_detector import HVACAnomalyDetector
from .lstm_predictor import HVACLSTMPredictor

__all__ = [
    'HVACDataProcessor',
    'HVACAnomalyDetector',
    'HVACLSTMPredictor'
]
