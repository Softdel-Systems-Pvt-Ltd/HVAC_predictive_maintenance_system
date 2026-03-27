"""
HVAC Predictive Maintenance System
Main Training Script

This script orchestrates the complete training pipeline:
1. Data loading and preprocessing
2. Anomaly detection training
3. LSTM model training
4. Model evaluation and saving
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

from src.data_processor import HVACDataProcessor
from src.anomaly_detector import HVACAnomalyDetector
from src.lstm_predictor import HVACLSTMPredictor


def create_synthetic_labels(df, anomaly_scores):
    """
    Create synthetic failure labels based on anomaly scores.
    In production, use actual failure timestamps.
    
    Args:
        df: Processed DataFrame
        anomaly_scores: Anomaly scores from detector
        
    Returns:
        Binary labels (0=normal, 1=potential failure)
    """
    # Label high anomaly scores as potential failures
    threshold = 0.7
    labels = (anomaly_scores > threshold).astype(int)
    
    return labels


def train_complete_pipeline():
    """
    Complete training pipeline.
    """
    print("\n" + "="*80)
    print("🚀 HVAC PREDICTIVE MAINTENANCE - COMPLETE TRAINING PIPELINE")
    print("="*80)
    
    # ==========================================================================
    # STEP 1: DATA PROCESSING
    # ==========================================================================
    print("\n" + "="*80)
    print("STEP 1: DATA PROCESSING")
    print("="*80)
    
    processor = HVACDataProcessor()
    df_processed, scaler = processor.process_pipeline(save_processed=True)
    
    # Get feature columns (exclude timestamp)
    timestamp_col = processor.config['processing']['timestamp_col']
    feature_cols = [col for col in df_processed.columns if col != timestamp_col]
    
    print(f"\n✅ Processed {len(df_processed):,} rows with {len(feature_cols)} features")
    
    # ==========================================================================
    # STEP 2: ANOMALY DETECTION
    # ==========================================================================
    print("\n" + "="*80)
    print("STEP 2: ANOMALY DETECTION TRAINING")
    print("="*80)
    
    # Prepare data for anomaly detection
    X_anomaly = df_processed[feature_cols].values
    
    # Split into train and test (80/20)
    split_idx = int(len(X_anomaly) * 0.8)
    X_anomaly_train = X_anomaly[:split_idx]
    X_anomaly_test = X_anomaly[split_idx:]
    
    # Train anomaly detectors
    anomaly_detector = HVACAnomalyDetector()
    anomaly_detector.initialize_detectors()
    anomaly_detector.fit(X_anomaly_train)
    
    # Test on test set
    print("\n📊 Testing anomaly detection...")
    ensemble_pred, individual_pred = anomaly_detector.predict_ensemble(X_anomaly_test)
    
    # Get anomaly scores
    scores = anomaly_detector.get_anomaly_scores(X_anomaly_test)
    anomaly_scores_all = anomaly_detector.get_anomaly_scores(X_anomaly)
    
    # Analyze anomalies
    timestamps = df_processed[timestamp_col].values[split_idx:]
    analysis = anomaly_detector.analyze_anomalies(
        X_anomaly_test, 
        timestamps=timestamps,
        feature_names=feature_cols
    )
    
    # Save anomaly analysis
    os.makedirs('results', exist_ok=True)
    analysis.to_csv('results/anomaly_analysis.csv', index=False)
    print("\n💾 Anomaly analysis saved: results/anomaly_analysis.csv")
    
    # Save trained anomaly detectors
    anomaly_detector.save_models()
    
    # ==========================================================================
    # STEP 3: CREATE LABELS FOR LSTM
    # ==========================================================================
    print("\n" + "="*80)
    print("STEP 3: CREATING FAILURE LABELS")
    print("="*80)
    
    # Create synthetic labels based on anomaly scores
    labels = create_synthetic_labels(df_processed, anomaly_scores_all['average'])
    
    print(f"  Failure samples: {np.sum(labels)} ({np.mean(labels)*100:.2f}%)")
    print(f"  Normal samples: {np.sum(labels == 0)} ({np.mean(labels==0)*100:.2f}%)")
    
    # ==========================================================================
    # STEP 4: PREPARE SEQUENCES FOR LSTM
    # ==========================================================================
    print("\n" + "="*80)
    print("STEP 4: PREPARING SEQUENCES FOR LSTM")
    print("="*80)
    
    sequence_length = processor.config['processing']['sequence_length']
    
    # Select most important features to reduce memory usage
    # Use base sensor readings + key engineered features
    important_features = [
        'T_Supply', 'T_Return', 'SP_Return', 'T_Saturation', 'T_Outdoor',
        'RH_Supply', 'RH_Return', 'RH_Outdoor', 'Energy', 'Power',
        'temp_diff', 'humidity_diff', 'hour_sin', 'hour_cos',
        'day_sin', 'day_cos', 'is_weekend', 'is_business_hours'
    ]
    
    # Filter to only features that exist
    available_features = [f for f in important_features if f in feature_cols]
    print(f"  Using {len(available_features)} key features (from {len(feature_cols)} total)")
    
    # Convert to numpy array once for efficiency
    data_array = df_processed[available_features].values
    
    # Pre-allocate arrays for better memory efficiency
    n_sequences = len(df_processed) - sequence_length
    X = np.zeros((n_sequences, sequence_length, len(available_features)), dtype=np.float32)
    y = np.zeros(n_sequences, dtype=np.float32)
    
    # Create sequences in batches to avoid memory issues
    print("  Creating sequences...")
    batch_size = 1000
    for batch_start in range(0, n_sequences, batch_size):
        batch_end = min(batch_start + batch_size, n_sequences)
        for i in range(batch_start, batch_end):
            X[i] = data_array[i:i + sequence_length]
            y[i] = labels[i + sequence_length]
        
        if (batch_end) % 5000 == 0:
            print(f"    Progress: {batch_end:,}/{n_sequences:,} sequences")
    
    print(f"✅ Created {len(X):,} sequences")
    print(f"  Sequence shape: {X.shape}")
    print(f"  Labels shape: {y.shape}")
    print(f"  Memory usage: {X.nbytes / (1024**2):.1f} MB")
    
    # ==========================================================================
    # STEP 5: TRAIN/VAL/TEST SPLIT
    # ==========================================================================
    print("\n" + "="*80)
    print("STEP 5: SPLITTING DATA")
    print("="*80)
    
    # Split into train, validation, and test sets
    # First split: 80% train+val, 20% test
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Second split: 80% train, 20% val (of the train_val set)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.2, random_state=42, stratify=y_train_val
    )
    
    print(f"  Training set: {len(X_train):,} samples")
    print(f"  Validation set: {len(X_val):,} samples")
    print(f"  Test set: {len(X_test):,} samples")
    
    # ==========================================================================
    # STEP 6: TRAIN LSTM MODEL
    # ==========================================================================
    print("\n" + "="*80)
    print("STEP 6: TRAINING LSTM MODEL")
    print("="*80)
    
    # Initialize predictor
    lstm_predictor = HVACLSTMPredictor()
    
    # Build and train model
    input_shape = (X_train.shape[1], X_train.shape[2])
    lstm_predictor.build_lstm_model(input_shape, output_dim=1)
    
    # Train
    history = lstm_predictor.train(X_train, y_train, X_val, y_val)
    
    # ==========================================================================
    # STEP 7: EVALUATE MODEL
    # ==========================================================================
    print("\n" + "="*80)
    print("STEP 7: MODEL EVALUATION")
    print("="*80)
    
    # Evaluate on test set
    test_metrics = lstm_predictor.evaluate(X_test, y_test)
    
    # Make predictions on test set
    y_pred_prob = lstm_predictor.predict(X_test)
    y_pred = (y_pred_prob > 0.5).astype(int)
    
    # Calculate additional metrics
    from sklearn.metrics import classification_report, confusion_matrix
    
    print("\n📊 Classification Report:")
    print(classification_report(y_test, y_pred, 
                               target_names=['Normal', 'Failure']))
    
    print("\n📊 Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    
    # ==========================================================================
    # STEP 8: SAVE MODELS AND RESULTS
    # ==========================================================================
    print("\n" + "="*80)
    print("STEP 8: SAVING MODELS AND RESULTS")
    print("="*80)
    
    # Save LSTM model
    lstm_predictor.save_model()
    
    # Plot training history
    lstm_predictor.plot_training_history()
    
    # Save evaluation results
    results = {
        'test_metrics': test_metrics,
        'data_summary': {
            'total_samples': len(df_processed),
            'sequence_length': sequence_length,
            'n_features': len(feature_cols),
            'train_samples': len(X_train),
            'val_samples': len(X_val),
            'test_samples': len(X_test)
        }
    }
    
    import json
    with open('results/training_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print("💾 Training results saved: results/training_results.json")
    
    # ==========================================================================
    # FINAL SUMMARY
    # ==========================================================================
    print("\n" + "="*80)
    print("✅ TRAINING PIPELINE COMPLETE!")
    print("="*80)
    
    print("\n📂 Generated Files:")
    print("  ✅ data/processed/hvac_processed.csv")
    print("  ✅ models/scalers/data_scaler.pkl")
    print("  ✅ models/anomaly_detectors/*.pkl")
    print("  ✅ models/predictive/hvac_lstm_model.h5")
    print("  ✅ results/anomaly_analysis.csv")
    print("  ✅ results/training_results.json")
    print("  ✅ training_history.png")
    
    print("\n🎯 Model Performance Summary:")
    for metric, value in test_metrics.items():
        print(f"  {metric}: {value:.4f}")
    
    print("\n🚀 Next Steps:")
    print("  1. Review training_history.png for model convergence")
    print("  2. Check results/anomaly_analysis.csv for anomaly patterns")
    print("  3. Run the web application: python app_new.py")
    print("  4. Test predictions with new data")
    
    print("\n" + "="*80)
    
    return {
        'processor': processor,
        'anomaly_detector': anomaly_detector,
        'lstm_predictor': lstm_predictor,
        'test_metrics': test_metrics
    }


if __name__ == "__main__":
    try:
        results = train_complete_pipeline()
        print("\n✅ All operations completed successfully!")
        
    except Exception as e:
        print(f"\n❌ Error during training: {str(e)}")
        import traceback
        traceback.print_exc()
