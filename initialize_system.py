"""
HVAC Predictive Maintenance System - Initialization Script

Run this script first to set up your environment.
"""

import os
import sys
import subprocess


def print_header(text):
    """Print formatted header."""
    print("\n" + "="*80)
    print(f"  {text}")
    print("="*80 + "\n")


def check_python_version():
    """Check if Python version is compatible."""
    print_header("1. Checking Python Version")
    
    version = sys.version_info
    print(f"Python version: {version.major}.{version.minor}.{version.micro}")
    
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python 3.8 or higher is required!")
        print("   Please upgrade Python and try again.")
        return False
    
    print("✅ Python version is compatible")
    return True


def create_directories():
    """Create necessary directories."""
    print_header("2. Creating Directory Structure")
    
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
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"  ✅ {directory}")
    
    # Create __init__.py
    init_file = 'src/__init__.py'
    if not os.path.exists(init_file):
        with open(init_file, 'w') as f:
            f.write('"""HVAC Predictive Maintenance System"""\n')
    
    print("\n✅ All directories created")


def install_dependencies():
    """Install required Python packages."""
    print_header("3. Installing Dependencies")
    
    print("This may take 5-10 minutes...\n")
    
    try:
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "--upgrade", "pip"
        ])
        print("✅ pip upgraded\n")
        
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "-r", "requirements_new.txt"
        ])
        print("\n✅ All dependencies installed successfully")
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Error installing dependencies: {e}")
        print("   Try running manually: pip install -r requirements_new.txt")
        return False


def verify_installation():
    """Verify key packages are installed."""
    print_header("4. Verifying Installation")
    
    packages = [
        ('pandas', 'Data processing'),
        ('numpy', 'Numerical computing'),
        ('sklearn', 'Machine learning'),
        ('tensorflow', 'Deep learning'),
        ('flask', 'Web framework'),
        ('yaml', 'Configuration')
    ]
    
    all_ok = True
    
    for package, description in packages:
        try:
            __import__(package)
            print(f"  ✅ {package:15} - {description}")
        except ImportError:
            print(f"  ❌ {package:15} - Not found!")
            all_ok = False
    
    if all_ok:
        print("\n✅ All required packages are installed")
    else:
        print("\n⚠️ Some packages are missing. Try reinstalling.")
    
    return all_ok


def check_dataset():
    """Check if dataset file exists."""
    print_header("5. Checking Dataset")
    
    # Load config to get dataset path
    try:
        import yaml
        with open('config.yaml', 'r') as f:
            config = yaml.safe_load(f)
        
        dataset_path = config['data']['raw_path']
        
        if os.path.exists(dataset_path):
            file_size = os.path.getsize(dataset_path) / (1024 * 1024)  # MB
            print(f"  ✅ Dataset found: {dataset_path}")
            print(f"  📊 File size: {file_size:.2f} MB")
            return True
        else:
            print(f"  ⚠️ Dataset not found: {dataset_path}")
            print("\n  Please update the path in config.yaml or")
            print("  download the dataset from:")
            print("  https://data.mendeley.com/datasets/mjhr46dkj6/1")
            return False
            
    except Exception as e:
        print(f"  ⚠️ Could not check dataset: {e}")
        return False


def print_next_steps():
    """Print next steps for the user."""
    print_header("🎉 Setup Complete!")
    
    print("""
Next Steps:
───────────

1. VERIFY DATASET PATH
   • Open: config.yaml
   • Update the 'raw_path' to point to your HVAC CSV file
   • Save the file

2. EXPLORE DATA (Optional)
   jupyter notebook 01_data_exploration_preprocessing.ipynb
   
3. TRAIN MODELS
   python train_pipeline.py
   
   ⏱️ This takes 20-30 minutes and will:
      • Process the data
      • Train anomaly detectors
      • Train LSTM prediction model
      • Save all models

4. START WEB APPLICATION
   python app_new.py
   
   Then open: http://localhost:5000

5. UPLOAD & ANALYZE
   • Upload your CSV file
   • Get real-time predictions
   • View maintenance recommendations

───────────────────────────────────────────────────────────────────

📚 Documentation:
   • Full Guide: README_NEW.md
   • Quick Start: QUICK_START.md
   • Configuration: config.yaml

❓ Need Help?
   • Check troubleshooting section in README_NEW.md
   • Review training logs for errors
   • Verify all dependencies installed

───────────────────────────────────────────────────────────────────
    """)


def main():
    """Main initialization function."""
    print("""
    ╔═══════════════════════════════════════════════════════════════╗
    ║                                                               ║
    ║        HVAC PREDICTIVE MAINTENANCE SYSTEM                     ║
    ║        Initialization Script                                  ║
    ║                                                               ║
    ╚═══════════════════════════════════════════════════════════════╝
    """)
    
    # Step 1: Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Step 2: Create directories
    create_directories()
    
    # Step 3: Install dependencies
    print("\n⚠️ About to install dependencies...")
    response = input("Continue? (y/n): ").lower()
    
    if response == 'y':
        if not install_dependencies():
            print("\n⚠️ Installation had issues. Please review errors above.")
    else:
        print("\n⏭️ Skipping dependency installation.")
        print("   Run manually: pip install -r requirements_new.txt")
    
    # Step 4: Verify installation
    verify_installation()
    
    # Step 5: Check dataset
    check_dataset()
    
    # Final steps
    print_next_steps()
    
    print("✅ Initialization complete!")
    print("\nYou can now proceed with training and deployment.\n")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️ Setup interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Error during setup: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
