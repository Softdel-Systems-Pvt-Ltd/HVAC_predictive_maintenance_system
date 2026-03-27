"""
Test script to verify forecasting implementation
"""

import os
import sys

def test_imports():
    """Test that all modules can be imported"""
    print("Testing imports...")
    try:
        import forecasting_model
        print("  ✓ forecasting_model")
    except Exception as e:
        print(f"  ✗ forecasting_model: {e}")
        return False
    
    try:
        import forecasting_data_processing
        print("  ✓ forecasting_data_processing")
    except Exception as e:
        print(f"  ✗ forecasting_data_processing: {e}")
        return False
    
    try:
        import train_forecasting
        print("  ✓ train_forecasting")
    except Exception as e:
        print(f"  ✗ train_forecasting: {e}")
        return False
    
    try:
        import predict_maintenance
        print("  ✓ predict_maintenance")
    except Exception as e:
        print(f"  ✗ predict_maintenance: {e}")
        return False
    
    return True


def test_data_processing():
    """Test data processing functions"""
    print("\nTesting data processing...")
    try:
        from forecasting_data_processing import create_sequences
        import pandas as pd
        import numpy as np
        
        # Create dummy data
        data = pd.DataFrame({
            'sensor_temp': np.random.randn(100),
            'sensor_pressure': np.random.randn(100),
            'sensor_humidity': np.random.randn(100),
            'failure': np.random.randint(0, 2, 100)
        })
        
        features = ['sensor_temp', 'sensor_pressure', 'sensor_humidity']
        labels = 'failure'
        
        X, y = create_sequences(data, sequence_length=10, forecast_horizon=5, 
                               features=features, labels=labels)
        
        assert X.shape[0] > 0, "No sequences created"
        assert X.shape[1] == 10, "Incorrect sequence length"
        assert X.shape[2] == 3, "Incorrect number of features"
        assert y.shape[1] == 5, "Incorrect forecast horizon"
        
        print(f"  ✓ Created {X.shape[0]} sequences")
        print(f"  ✓ Input shape: {X.shape}")
        print(f"  ✓ Output shape: {y.shape}")
        return True
        
    except Exception as e:
        print(f"  ✗ Data processing failed: {e}")
        return False


def test_model_building():
    """Test model building"""
    print("\nTesting model building...")
    try:
        from forecasting_model import (
            build_lstm_forecasting_model,
            build_gru_forecasting_model,
            build_cnn_lstm_forecasting_model
        )
        
        input_shape = (24, 3)
        forecast_horizon = 12
        
        # Test LSTM
        model_lstm = build_lstm_forecasting_model(input_shape, forecast_horizon, output_dim=1)
        assert model_lstm is not None
        print(f"  ✓ LSTM model built ({model_lstm.count_params():,} parameters)")
        
        # Test GRU
        model_gru = build_gru_forecasting_model(input_shape, forecast_horizon, output_dim=1)
        assert model_gru is not None
        print(f"  ✓ GRU model built ({model_gru.count_params():,} parameters)")
        
        # Test CNN-LSTM
        model_cnn = build_cnn_lstm_forecasting_model(input_shape, forecast_horizon, output_dim=1)
        assert model_cnn is not None
        print(f"  ✓ CNN-LSTM model built ({model_cnn.count_params():,} parameters)")
        
        return True
        
    except Exception as e:
        print(f"  ✗ Model building failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_time_to_failure():
    """Test time-to-failure calculation"""
    print("\nTesting time-to-failure calculation...")
    try:
        from forecasting_model import calculate_time_to_failure
        import numpy as np
        
        # Test case 1: Failure predicted
        predictions = np.array([0.2, 0.3, 0.6, 0.8, 0.7])
        ttf = calculate_time_to_failure(predictions, threshold=0.5)
        
        assert 'output_0' in ttf
        assert ttf['output_0']['time_to_failure_minutes'] == 15  # 3rd step * 5 min
        print(f"  ✓ Failure detected at step 3 (15 minutes)")
        
        # Test case 2: No failure
        predictions = np.array([0.1, 0.2, 0.3, 0.2, 0.1])
        ttf = calculate_time_to_failure(predictions, threshold=0.5)
        
        assert ttf['output_0']['time_to_failure_minutes'] is None
        print(f"  ✓ No failure detected (max prob: {ttf['output_0']['failure_probability']:.2f})")
        
        return True
        
    except Exception as e:
        print(f"  ✗ Time-to-failure calculation failed: {e}")
        return False


def test_file_structure():
    """Test that all required files exist"""
    print("\nTesting file structure...")
    required_files = [
        'forecasting_model.py',
        'forecasting_data_processing.py',
        'train_forecasting.py',
        'predict_maintenance.py',
        'demo_forecasting.py',
        'visualize_forecasts.py',
        'FORECASTING_GUIDE.md',
        'FORECASTING_SUMMARY.md',
    ]
    
    all_exist = True
    for filename in required_files:
        if os.path.exists(filename):
            print(f"  ✓ {filename}")
        else:
            print(f"  ✗ {filename} (missing)")
            all_exist = False
    
    return all_exist


def test_data_file():
    """Test that data file exists"""
    print("\nTesting data file...")
    if os.path.exists('hvac_large_dataset.csv'):
        import pandas as pd
        df = pd.read_csv('hvac_large_dataset.csv')
        print(f"  ✓ hvac_large_dataset.csv ({len(df):,} rows)")
        return True
    else:
        print("  ✗ hvac_large_dataset.csv (missing)")
        return False


def main():
    print("=" * 80)
    print("FORECASTING IMPLEMENTATION VERIFICATION")
    print("=" * 80)
    
    results = {}
    
    results['File Structure'] = test_file_structure()
    results['Data File'] = test_data_file()
    results['Imports'] = test_imports()
    results['Data Processing'] = test_data_processing()
    results['Model Building'] = test_model_building()
    results['Time-to-Failure'] = test_time_to_failure()
    
    print("\n" + "=" * 80)
    print("TEST RESULTS SUMMARY")
    print("=" * 80)
    
    for test_name, passed in results.items():
        status = "✓ PASSED" if passed else "✗ FAILED"
        print(f"{test_name:<25} {status}")
    
    all_passed = all(results.values())
    
    print("=" * 80)
    if all_passed:
        print("✓ ALL TESTS PASSED")
        print("\nYou can now:")
        print("  1. Train models: python train_forecasting.py")
        print("  2. Run demo: python demo_forecasting.py")
        print("  3. Make predictions: python predict_maintenance.py")
    else:
        print("✗ SOME TESTS FAILED")
        print("\nPlease fix the issues above before proceeding.")
    print("=" * 80)
    
    return 0 if all_passed else 1


if __name__ == '__main__':
    sys.exit(main())
