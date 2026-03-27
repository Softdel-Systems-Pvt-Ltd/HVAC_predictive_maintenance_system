import requests
import json
import sys

BASE_URL = "http://localhost:5000"

print("="*80)
print("DETAILED DASHBOARD API TEST")
print("="*80)

# Test 1: Analyze endpoint
print("\n[TEST] Testing /api/dashboard/analyze endpoint...")
print("-" * 80)

try:
    response = requests.post(f"{BASE_URL}/api/dashboard/analyze", timeout=30)
    
    print(f"Status Code: {response.status_code}")
    
    if response.status_code == 200:
        data = response.json()
        
        print("\n[SUCCESS] Analysis data structure:")
        print("=" * 80)
        
        # Pretty print the entire response
        print(json.dumps(data, indent=2))
        
        print("\n" + "=" * 80)
        print("DATA STRUCTURE SUMMARY:")
        print("-" * 80)
        
        # Check each section
        if 'failure_prediction' in data:
            fp = data['failure_prediction']
            print("\n[OK] failure_prediction exists")
            
            if 'degradation_trend' in fp:
                print("  [OK] degradation_trend exists")
                dt = fp['degradation_trend']
                print(f"     - Keys: {list(dt.keys())}")
                if 'time_steps' in dt:
                    print(f"     - time_steps: {len(dt['time_steps'])} items")
                    print(f"     - First few: {dt['time_steps'][:5]}")
                if 'probabilities' in dt:
                    print(f"     - probabilities: {len(dt['probabilities'])} items")
                    print(f"     - First few: {dt['probabilities'][:5]}")
            else:
                print("  [MISSING] degradation_trend MISSING!")
            
            if 'multi_horizon_forecast' in fp:
                print("  [OK] multi_horizon_forecast exists")
                mh = fp['multi_horizon_forecast']
                print(f"     - Horizons: {list(mh.keys())}")
            else:
                print("  [MISSING] multi_horizon_forecast MISSING!")
                
        else:
            print("[MISSING] failure_prediction MISSING!")
        
        if 'anomaly_detection' in data:
            print("\n[OK] anomaly_detection exists")
        else:
            print("\n[MISSING] anomaly_detection MISSING!")
            
    else:
        print(f"[ERROR] Status {response.status_code}")
        print(f"Response: {response.text}")
        
except requests.exceptions.ConnectionError:
    print("[ERROR] Cannot connect to server. Is it running on localhost:5000?")
    print("   Start it with: python app_new.py")
    sys.exit(1)
except Exception as e:
    print(f"[ERROR] {e}")
    import traceback
    traceback.print_exc()

print("\n" + "="*80)

