"""
Quick test script to verify dashboard API endpoints
"""
import requests
import json

BASE_URL = "http://localhost:5000"

print("🧪 Testing HVAC Dashboard API")
print("="*60)

# Test 1: Check if server is running
print("\n1️⃣ Testing /status endpoint...")
try:
    response = requests.get(f"{BASE_URL}/status")
    print(f"   Status Code: {response.status_code}")
    print(f"   Response: {json.dumps(response.json(), indent=2)}")
except Exception as e:
    print(f"   ❌ Error: {e}")

# Test 2: Check test-dashboard endpoint
print("\n2️⃣ Testing /test-dashboard endpoint...")
try:
    response = requests.get(f"{BASE_URL}/test-dashboard")
    print(f"   Status Code: {response.status_code}")
    print(f"   Response: {json.dumps(response.json(), indent=2)}")
except Exception as e:
    print(f"   ❌ Error: {e}")

# Test 3: Check dashboard stats
print("\n3️⃣ Testing /api/dashboard/stats endpoint...")
try:
    response = requests.get(f"{BASE_URL}/api/dashboard/stats")
    print(f"   Status Code: {response.status_code}")
    data = response.json()
    print(f"   Total uploads: {data.get('total_uploads', 0)}")
    print(f"   Recent files: {len(data.get('recent_files', []))}")
    if data.get('recent_files'):
        print(f"   Most recent: {data['recent_files'][0]['name']}")
except Exception as e:
    print(f"   ❌ Error: {e}")

# Test 4: Try analysis
print("\n4️⃣ Testing /api/dashboard/analyze endpoint...")
try:
    response = requests.post(f"{BASE_URL}/api/dashboard/analyze")
    print(f"   Status Code: {response.status_code}")
    if response.status_code == 200:
        data = response.json()
        print(f"   ✅ Analysis successful!")
        print(f"   Data points: {data.get('data_points', 'N/A')}")
        if 'anomaly_detection' in data:
            print(f"   Anomalies: {data['anomaly_detection'].get('total_anomalies', 'N/A')}")
        if 'failure_prediction' in data:
            prob = data['failure_prediction'].get('current_state', {}).get('probability', 'N/A')
            print(f"   Failure risk: {prob}%")
    else:
        print(f"   ❌ Error: {response.json()}")
except Exception as e:
    print(f"   ❌ Error: {e}")

print("\n" + "="*60)
print("✅ Test complete!")
