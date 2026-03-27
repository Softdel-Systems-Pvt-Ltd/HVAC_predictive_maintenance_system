# HVAC Application Update Summary

## New Features Added

### 1. **Two-Mode Interface**
   - **Home Page** (`home.html`): Landing page with two options
     - Batch Processing mode
     - Single Prediction mode

### 2. **Batch Processing Mode** 
   - Upload CSV or Excel files with multiple sensor records
   - Process all records through ML models in one go
   - Download processed file with predictions added as new columns
   
   **Added Columns:**
   - `sensor_temp_failure` & `sensor_temp_confidence`
   - `sensor_pressure_failure` & `sensor_pressure_confidence`
   - `sensor_humidity_failure` & `sensor_humidity_confidence`
   - `equipment_failure` & `equipment_confidence`
   - `system_failure` & `system_confidence`

   **File Requirements:**
   - **Required columns**: `sensor_temp`, `sensor_pressure`, `sensor_humidity`
   - **Optional columns**: `runtime_hours`, `load_factor`, `zone_temp_avg`, `zone_humidity_avg`
   - **Supported formats**: CSV, XLSX, XLS
   - **Max file size**: 16MB

### 3. **Single Prediction Mode** (Existing, Now Separated)
   - Individual record prediction via web form
   - Kept original `form.html` and `result.html` functionality
   - Added navigation back to home page

## Files Created/Modified

### New Files:
1. `templates/home.html` - Landing page with mode selection
2. `templates/batch_upload.html` - Batch file upload interface
3. `templates/batch_result.html` - Batch processing results page
4. `uploads/` - Directory for storing uploaded and processed files
5. `sample_batch_upload.csv` - Example CSV file for batch processing
6. `.gitignore` - Git ignore file to exclude uploads and cache
7. `uploads/.gitkeep` - Keeps uploads folder in git

### Modified Files:
1. `app.py` - Added batch processing routes and logic
   - `/` - Home page route
   - `/batch` - Batch upload page
   - `/single` - Single prediction page
   - `/process_batch` - Batch file processing endpoint
   - `/download/<filename>` - Download processed file
   
2. `templates/index.html` - Added back button to home page

3. `requirements.txt` - Added `openpyxl>=3.1.2` for Excel support

4. `README.md` - Updated with new features documentation

5. `PROJECT_SUMMARY.md` - Updated with batch processing architecture

## How to Use

### Batch Processing:
1. Start the app: `python app.py`
2. Navigate to http://localhost:5000
3. Click "Batch Processing"
4. Upload a CSV/Excel file with required columns
5. Download the processed file with predictions

### Single Prediction:
1. Start the app: `python app.py`
2. Navigate to http://localhost:5000
3. Click "Single Prediction"
4. Enter sensor values manually
5. View instant predictions

## Technical Implementation

- **File Upload**: Uses Flask's `send_file` and `secure_filename` for safe file handling
- **Processing**: Pandas for CSV/Excel reading, model predictions applied row-by-row
- **Output**: Processed files saved with timestamp in `uploads/` folder
- **UI/UX**: Modern, responsive design with clear navigation between modes
- **Error Handling**: Validation for file types, required columns, and processing errors

## Next Steps (Optional Enhancements)

- Add progress bar for large file processing
- Implement async processing for very large files
- Add data visualization charts for batch results
- Export summary statistics alongside processed files
- Add authentication for production deployment
