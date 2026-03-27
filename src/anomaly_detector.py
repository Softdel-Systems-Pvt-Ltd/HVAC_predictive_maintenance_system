"""
HVAC Predictive Maintenance System
Anomaly Detection Module

This module implements multiple anomaly detection algorithms
for HVAC system monitoring.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor
from sklearn.cluster import DBSCAN
import joblib
import os
import yaml


class HVACAnomalyDetector:
    """
    Multi-algorithm anomaly detection for HVAC systems.
    """
    
    def __init__(self, config_path='config.yaml'):
        """Initialize with configuration."""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.detectors = {}
        self.contamination = self.config['anomaly_detection']['contamination']
        self.ensemble_threshold = self.config['anomaly_detection']['ensemble_threshold']
        
    def initialize_detectors(self):
        """Initialize all anomaly detection algorithms."""
        print("\n🔧 Initializing anomaly detectors...")
        
        algorithms = self.config['anomaly_detection']['algorithms']
        
        if 'isolation_forest' in algorithms:
            self.detectors['isolation_forest'] = IsolationForest(
                contamination=self.contamination,
                random_state=42,
                n_estimators=100
            )
            print("  ✅ Isolation Forest initialized")
        
        if 'one_class_svm' in algorithms:
            self.detectors['one_class_svm'] = OneClassSVM(
                nu=self.contamination,
                kernel='rbf',
                gamma='auto'
            )
            print("  ✅ One-Class SVM initialized")
        
        if 'local_outlier_factor' in algorithms:
            self.detectors['local_outlier_factor'] = LocalOutlierFactor(
                contamination=self.contamination,
                novelty=True,
                n_neighbors=20
            )
            print("  ✅ Local Outlier Factor initialized")
        
        return self.detectors
    
    def fit(self, X):
        """
        Fit all anomaly detectors.
        
        Args:
            X: Training data (numpy array or DataFrame)
            
        Returns:
            self
        """
        print("\n🎯 Training anomaly detectors...")
        
        if isinstance(X, pd.DataFrame):
            X = X.values
        
        if len(self.detectors) == 0:
            self.initialize_detectors()
        
        for name, detector in self.detectors.items():
            print(f"  Training {name}...")
            detector.fit(X)
            print(f"  ✅ {name} trained")
        
        print("\n✅ All detectors trained successfully")
        return self
    
    def predict_single(self, X, detector_name):
        """
        Predict anomalies using a single detector.
        
        Args:
            X: Input data
            detector_name: Name of the detector to use
            
        Returns:
            Predictions (-1 for anomaly, 1 for normal)
        """
        if isinstance(X, pd.DataFrame):
            X = X.values
        
        detector = self.detectors[detector_name]
        predictions = detector.predict(X)
        
        return predictions
    
    def predict_ensemble(self, X):
        """
        Predict anomalies using ensemble of all detectors.
        
        Args:
            X: Input data
            
        Returns:
            Ensemble predictions, individual predictions dict
        """
        if isinstance(X, pd.DataFrame):
            X = X.values
        
        print("\n🔍 Running ensemble anomaly detection...")
        
        all_predictions = {}
        
        # Get predictions from each detector
        for name, detector in self.detectors.items():
            predictions = detector.predict(X)
            all_predictions[name] = predictions
            
            anomaly_count = np.sum(predictions == -1)
            anomaly_pct = (anomaly_count / len(predictions)) * 100
            print(f"  {name}: {anomaly_count} anomalies ({anomaly_pct:.2f}%)")
        
        # Ensemble voting: anomaly if threshold number of detectors agree
        predictions_array = np.array(list(all_predictions.values()))
        
        # Count votes for anomaly (-1)
        anomaly_votes = np.sum(predictions_array == -1, axis=0)
        
        # Ensemble decision
        ensemble_predictions = np.where(
            anomaly_votes >= self.ensemble_threshold,
            -1,  # Anomaly
            1    # Normal
        )
        
        total_anomalies = np.sum(ensemble_predictions == -1)
        anomaly_pct = (total_anomalies / len(ensemble_predictions)) * 100
        print(f"\n  🎯 Ensemble: {total_anomalies} anomalies ({anomaly_pct:.2f}%)")
        
        return ensemble_predictions, all_predictions
    
    def get_anomaly_scores(self, X):
        """
        Get anomaly scores from each detector.
        
        Args:
            X: Input data
            
        Returns:
            Dictionary of scores for each detector
        """
        if isinstance(X, pd.DataFrame):
            X = X.values
        
        scores = {}
        
        for name, detector in self.detectors.items():
            if name == 'isolation_forest':
                # Isolation Forest: score_samples (lower = more anomalous)
                score = detector.score_samples(X)
                # Convert to probability-like (0 to 1, higher = more anomalous)
                score = 1 / (1 + np.exp(score))  # Sigmoid transformation
                
            elif name == 'local_outlier_factor':
                # LOF: negative_outlier_factor (lower = more anomalous)
                score = -detector.score_samples(X)
                score = 1 / (1 + np.exp(-score))  # Sigmoid transformation
                
            else:
                # For others, use decision function
                score = -detector.decision_function(X)
                score = 1 / (1 + np.exp(-score))  # Sigmoid transformation
            
            scores[name] = score
        
        # Average score
        scores['average'] = np.mean(list(scores.values()), axis=0)
        
        return scores
    
    def analyze_anomalies(self, X, timestamps=None, feature_names=None):
        """
        Comprehensive anomaly analysis.
        
        Args:
            X: Input data
            timestamps: Optional timestamps for each data point
            feature_names: Optional feature names
            
        Returns:
            DataFrame with anomaly analysis
        """
        print("\n📊 Performing comprehensive anomaly analysis...")
        
        # Get ensemble predictions
        ensemble_pred, individual_pred = self.predict_ensemble(X)
        
        # Get anomaly scores
        scores = self.get_anomaly_scores(X)
        
        # Create analysis DataFrame
        analysis = pd.DataFrame()
        
        if timestamps is not None:
            analysis['timestamp'] = timestamps
        else:
            analysis['index'] = range(len(X))
        
        # Add predictions
        analysis['is_anomaly'] = (ensemble_pred == -1).astype(int)
        
        for name, pred in individual_pred.items():
            analysis[f'{name}_anomaly'] = (pred == -1).astype(int)
        
        # Add scores
        for name, score in scores.items():
            analysis[f'{name}_score'] = score
        
        # Add severity level based on average score
        def get_severity(score):
            if score >= 0.8:
                return 'CRITICAL'
            elif score >= 0.6:
                return 'HIGH'
            elif score >= 0.4:
                return 'MEDIUM'
            else:
                return 'LOW'
        
        analysis['severity'] = analysis['average_score'].apply(get_severity)
        
        # Anomaly statistics
        total_anomalies = analysis['is_anomaly'].sum()
        print(f"\n  📈 Total anomalies detected: {total_anomalies}")
        print(f"  📊 Severity distribution:")
        print(analysis[analysis['is_anomaly'] == 1]['severity'].value_counts())
        
        return analysis
    
    def save_models(self, output_dir=None):
        """Save all trained detectors."""
        if output_dir is None:
            output_dir = self.config['models']['anomaly_dir']
        
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"\n💾 Saving anomaly detectors to {output_dir}...")
        
        for name, detector in self.detectors.items():
            filepath = os.path.join(output_dir, f'{name}.pkl')
            joblib.dump(detector, filepath)
            print(f"  ✅ Saved {name}")
        
        print("✅ All detectors saved")
    
    def load_models(self, input_dir=None):
        """Load trained detectors."""
        if input_dir is None:
            input_dir = self.config['models']['anomaly_dir']
        
        print(f"\n📂 Loading anomaly detectors from {input_dir}...")
        
        self.detectors = {}
        algorithms = self.config['anomaly_detection']['algorithms']
        
        for algorithm in algorithms:
            filepath = os.path.join(input_dir, f'{algorithm}.pkl')
            if os.path.exists(filepath):
                self.detectors[algorithm] = joblib.load(filepath)
                print(f"  ✅ Loaded {algorithm}")
        
        print("✅ All detectors loaded")
        return self.detectors
    
    def detect_time_series_anomalies(self, X, window_size=96):
        """
        Detect anomalies in time series data using sliding windows.
        
        Args:
            X: Time series data
            window_size: Size of sliding window
            
        Returns:
            Anomaly predictions for each window
        """
        print(f"\n🔄 Detecting time series anomalies (window={window_size})...")
        
        if isinstance(X, pd.DataFrame):
            X = X.values
        
        n_samples = len(X)
        window_predictions = []
        
        for i in range(0, n_samples - window_size + 1, window_size // 4):
            window = X[i:i + window_size]
            
            # Get features (mean, std, min, max of window)
            window_features = np.array([
                np.mean(window, axis=0),
                np.std(window, axis=0),
                np.min(window, axis=0),
                np.max(window, axis=0)
            ]).flatten().reshape(1, -1)
            
            # Predict
            pred, _ = self.predict_ensemble(window_features)
            window_predictions.append({
                'start_idx': i,
                'end_idx': i + window_size,
                'is_anomaly': pred[0] == -1
            })
        
        print(f"✅ Analyzed {len(window_predictions)} windows")
        
        return pd.DataFrame(window_predictions)


def statistical_anomaly_detection(data, threshold=3):
    """
    Simple statistical anomaly detection using Z-score.
    
    Args:
        data: Input data (1D array)
        threshold: Z-score threshold
        
    Returns:
        Boolean array indicating anomalies
    """
    if isinstance(data, pd.Series):
        data = data.values
    
    mean = np.mean(data)
    std = np.std(data)
    
    z_scores = np.abs((data - mean) / std)
    anomalies = z_scores > threshold
    
    return anomalies


def iqr_anomaly_detection(data):
    """
    Anomaly detection using Interquartile Range (IQR).
    
    Args:
        data: Input data (1D array)
        
    Returns:
        Boolean array indicating anomalies
    """
    if isinstance(data, pd.Series):
        data = data.values
    
    Q1 = np.percentile(data, 25)
    Q3 = np.percentile(data, 75)
    IQR = Q3 - Q1
    
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    anomalies = (data < lower_bound) | (data > upper_bound)
    
    return anomalies


if __name__ == "__main__":
    # Test the anomaly detector
    print("🧪 Testing anomaly detector...")
    
    # Generate sample data
    from sklearn.datasets import make_blobs
    
    X_normal, _ = make_blobs(n_samples=1000, centers=1, 
                             cluster_std=1.0, random_state=42)
    X_anomaly, _ = make_blobs(n_samples=50, centers=1,
                             cluster_std=4.0, random_state=42)
    X = np.vstack([X_normal, X_anomaly])
    
    # Initialize and train
    detector = HVACAnomalyDetector()
    detector.initialize_detectors()
    detector.fit(X_normal)  # Train on normal data only
    
    # Predict on combined data
    predictions, individual = detector.predict_ensemble(X)
    
    print(f"\n✅ Test complete")
    print(f"Detected {np.sum(predictions == -1)} anomalies out of {len(X)} samples")
