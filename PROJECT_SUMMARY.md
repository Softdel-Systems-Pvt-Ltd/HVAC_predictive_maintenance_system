# HVAC Failure Prediction Project: Tech Stack, Architecture, and Assumptions

## Tech Stack
- **Python**: Main programming language
- **Flask**: Web framework for serving the UI and prediction API
- **TensorFlow/Keras**: Deep learning library for model building and inference
- **scikit-learn**: Data preprocessing (scaling, splitting)
- **pandas/numpy**: Data manipulation and generation
- **openpyxl**: Excel file processing for batch uploads
- **HTML/CSS (Jinja2 templates)**: Frontend UI for input and result display
- **joblib**: Model/scaler serialization

## Features
1. **Batch Processing Mode**
   - Upload CSV/Excel files with multiple records
   - Process all records through the ML models
   - Download results with prediction columns added
   - Supports up to 16MB file size
   - Predictions include failure flags and confidence scores

2. **Single Prediction Mode**
   - Enter individual sensor readings via web form
   - Get instant predictions for sensor, equipment, and system failures
   - View prediction history for the current session
   - Interactive results with visual feedback

## Project Flow & Architecture
1. **Data Generation**
   - Synthetic data is generated using `generate_dataset.py` with realistic distributions and rule-based failure logic.
   - The dataset includes per-sensor failure columns and overall failure flags.
   - Data frequency: 5 seconds intervals

2. **Data Processing**
   - `data_processing.py` handles loading, scaling, and splitting data for training/validation.

3. **Model Training**
   - `train.py` trains three models:
     - Sensor-level (multi-label: temp, pressure, humidity failures)
     - Equipment-level (binary)
     - System-level (binary)
   - Model validation accuracy is computed and saved for UI display.

4. **Model Serving**
   - `app.py` loads trained models and scalers.
   - Two modes: batch processing and single prediction
   - **Batch Mode**: Processes uploaded CSV/Excel files, adds prediction columns
   - **Single Mode**: Receives user input via web form, preprocesses it, and runs predictions
   - Returns predicted failures and model accuracies to the UI.

5. **Frontend/UI**
   - `home.html`: Landing page with two mode options
   - `batch_upload.html`: File upload interface for batch processing
   - `batch_result.html`: Shows processing results and download link
   - `index.html`: Single prediction form with history
   - Modern, responsive styling for usability

## Assumptions
- **Synthetic Data**: All data is generated, not from real sensors.
- **Failure Logic**: Sensor failures are determined by simple thresholds; equipment/system failures are based on sensor failures and additional conditions.
- **Model Output**: Sensor model is multi-label (predicts each sensor's failure independently); equipment/system models are binary.
- **Thresholds**: 0.5 is used as the probability cutoff for all model outputs.
- **UI/UX**: The web UI is for demonstration and not production-hardened.
- **File Processing**: Batch uploads are processed synchronously (not recommended for very large files in production).
- **No Real-Time**: The system is batch/stateless, not streaming or real-time.

## Project Explanation
This project is an end-to-end demonstration of predictive maintenance for HVAC (Heating, Ventilation, and Air Conditioning) systems using machine learning. It simulates sensor and operational data, applies rule-based logic to generate failure events, and trains deep learning models to predict failures at the sensor, equipment, and system levels. 

The web-based interface offers two modes: 
1. **Batch Processing** - for analyzing large datasets by uploading CSV/Excel files
2. **Single Prediction** - for real-time analysis of individual sensor readings

The project is modular, with clear separation between data generation, processing, model training, serving, and user interface, making it easy to extend or adapt for real-world scenarios. It also includes automated testing and model accuracy reporting for robust development and validation.

---
This project demonstrates a full ML workflow from synthetic data generation to model training, serving, and user-facing prediction with clear architecture and modular code.
