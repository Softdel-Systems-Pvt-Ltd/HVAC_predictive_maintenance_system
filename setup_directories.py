"""
Initialize Directory Structure

This script creates the necessary directory structure
for the HVAC Predictive Maintenance System.
"""

import os

# Directories to create
directories = [
    'models/anomaly_detectors',
    'models/predictive',
    'models/scalers',
    'data/processed',
    'data/features',
    'results',
    'uploads',
    'src',
    'templates'
]

def create_directories():
    """Create all necessary directories."""
    print("📁 Creating directory structure...\n")
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"  ✅ Created: {directory}")
    
    # Create __init__.py in src directory
    init_file = 'src/__init__.py'
    if not os.path.exists(init_file):
        with open(init_file, 'w') as f:
            f.write('"""HVAC Predictive Maintenance System - Source Module"""\n')
        print(f"  ✅ Created: {init_file}")
    
    print("\n✅ Directory structure created successfully!")
    print("\n📂 Project structure:")
    print("""
    HVAC 3/
    ├── models/
    │   ├── anomaly_detectors/
    │   ├── predictive/
    │   └── scalers/
    ├── data/
    │   ├── processed/
    │   └── features/
    ├── results/
    ├── uploads/
    ├── src/
    └── templates/
    """)

if __name__ == "__main__":
    create_directories()
