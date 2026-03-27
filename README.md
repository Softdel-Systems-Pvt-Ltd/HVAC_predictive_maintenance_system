# HVAC Failure Prediction System

## Features
- **Batch Processing**: Upload CSV/Excel files with multiple records for bulk predictions
- **Single Prediction**: Enter individual sensor readings for instant predictions
- **Multi-Level Failure Detection**: Sensor, Equipment, and System level predictions
- **User-Friendly Interface**: Modern, responsive web UI

## Setup Instructions

# Activate environment
# Windows CMD:
# python -m venv venv
venv\Scripts\activate

# Install packages
pip install -r requirements.txt

# Generate dataset (if needed)
python generate_dataset.py

# Train models
python train.py

# Start UI
python app.py
# Then visit http://localhost:5000 in your browser

## Using the Application

### Batch Processing
1. Navigate to "Batch Processing" from the home page
2. Upload a CSV or Excel file with the following columns:
   - **Required**: `sensor_temp`, `sensor_pressure`, `sensor_humidity`
   - **Optional**: `runtime_hours`, `load_factor`, `zone_temp_avg`, `zone_humidity_avg`
3. Click "Process File"
4. Watch the real-time progress bar with:
   - Current record count and percentage
   - Estimated time remaining
   - Processing status updates
5. Download the processed file when complete

### Single Prediction
1. Navigate to "Single Prediction" from the home page
2. Enter sensor readings and operational parameters
3. Get instant predictions for sensor, equipment, and system failures

# ---
# Docker Deployment Instructions

## Build and Run with Docker

1. Build the Docker image:
   ```sh
   docker-compose build
   ```
2. Start the app:
   ```sh
   docker-compose up
   ```
3. The app will be available at [http://localhost:5000](http://localhost:5000)

## Notes
- All dependencies and code are included in the Docker image.
- For production, consider using a WSGI server like Gunicorn and proper environment variables.
