"""
Quick Data Inspector
Check what columns are in your CSV file
"""

import pandas as pd
import sys

def inspect_csv(file_path):
    """Inspect CSV file and show column information."""
    print("\n" + "="*80)
    print("📋 CSV FILE INSPECTOR")
    print("="*80)
    
    try:
        # Load CSV
        df = pd.read_csv(file_path)
        
        print(f"\n📂 File: {file_path}")
        print(f"📊 Rows: {len(df):,}")
        print(f"📊 Columns: {len(df.columns)}")
        
        print("\n📋 Column Names:")
        for i, col in enumerate(df.columns, 1):
            print(f"   {i:2d}. {col}")
        
        print("\n📋 Data Types:")
        print(df.dtypes.to_string())
        
        print("\n📋 First 3 Rows:")
        print(df.head(3).to_string())
        
        print("\n📋 Basic Statistics:")
        print(df.describe().to_string())
        
        # Check for timestamp-like columns
        print("\n🕐 Potential Timestamp Columns:")
        timestamp_candidates = []
        for col in df.columns:
            col_lower = col.lower()
            if any(word in col_lower for word in ['time', 'date', 'ts', 'timestamp']):
                timestamp_candidates.append(col)
                print(f"   • {col}")
                print(f"     Sample: {df[col].iloc[0]}")
        
        if not timestamp_candidates:
            print("   ⚠️ No obvious timestamp column found!")
            print("   First column might be timestamp: " + df.columns[0])
            print(f"   Sample: {df[df.columns[0]].iloc[0]}")
        
        print("\n" + "="*80)
        print("✅ Inspection complete!")
        print("="*80)
        
        # Suggest fixes
        print("\n💡 SUGGESTED FIXES:")
        if timestamp_candidates:
            print(f"\n1. Update config.yaml:")
            print(f"   timestamp_col: \"{timestamp_candidates[0]}\"")
        else:
            print(f"\n1. Update config.yaml:")
            print(f"   timestamp_col: \"{df.columns[0]}\"  # Assuming first column is timestamp")
        
        print(f"\n2. Or rename column in CSV:")
        if timestamp_candidates:
            print(f"   Rename '{timestamp_candidates[0]}' to 'timestamp'")
        else:
            print(f"   Rename '{df.columns[0]}' to 'timestamp'")
        
        return True
        
    except FileNotFoundError:
        print(f"\n❌ Error: File not found: {file_path}")
        print("   Please check the file path!")
        return False
        
    except Exception as e:
        print(f"\n❌ Error reading file: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    # Get file path from command line or use default
    if len(sys.argv) > 1:
        file_path = sys.argv[1]
    else:
        # Try to load from config
        try:
            import yaml
            with open('config.yaml', 'r') as f:
                config = yaml.safe_load(f)
            file_path = config['data']['raw_path']
        except:
            print("Usage: python inspect_data.py <csv_file_path>")
            print("   Or: python inspect_data.py  (uses path from config.yaml)")
            sys.exit(1)
    
    inspect_csv(file_path)
