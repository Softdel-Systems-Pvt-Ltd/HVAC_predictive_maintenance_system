import pytest
import numpy as np
from app import app

def test_homepage():
    tester = app.test_client()
    response = tester.get('/')
    assert response.status_code == 200
    assert b'Enter Sensor and Equipment Values' in response.data

def test_predict_sensor_failure(monkeypatch):
    tester = app.test_client()
    # Simulate a case where all sensors fail
    form_data = {
        'sensor_temp': '30',
        'sensor_pressure': '1.3',
        'sensor_humidity': '60',
        'runtime_hours': '400',
        'load_factor': '1.1',
        'zone_temp_avg': '28',
        'zone_humidity_avg': '60'
    }
    response = tester.post('/predict', data=form_data)
    assert response.status_code == 200
    assert b'Multiple sensors failing' in response.data or b'Temperature' in response.data


def test_predict_no_failure(monkeypatch):
    tester = app.test_client()
    # Simulate a case where no sensors fail
    form_data = {
        'sensor_temp': '22',
        'sensor_pressure': '1.0',
        'sensor_humidity': '40',
        'runtime_hours': '100',
        'load_factor': '0.7',
        'zone_temp_avg': '21',
        'zone_humidity_avg': '42'
    }
    response = tester.post('/predict', data=form_data)
    assert response.status_code == 200
    assert b'None' in response.data


def test_predict_partial_failure(monkeypatch):
    tester = app.test_client()
    # Simulate a case where only humidity sensor fails
    form_data = {
        'sensor_temp': '24',
        'sensor_pressure': '1.1',
        'sensor_humidity': '60',
        'runtime_hours': '150',
        'load_factor': '0.8',
        'zone_temp_avg': '22',
        'zone_humidity_avg': '50'
    }
    response = tester.post('/predict', data=form_data)
    assert response.status_code == 200
    assert b'Humidity' in response.data


def test_predict_equipment_and_system(monkeypatch):
    tester = app.test_client()
    # Simulate a case where equipment and system should fail
    form_data = {
        'sensor_temp': '29',
        'sensor_pressure': '1.3',
        'sensor_humidity': '57',
        'runtime_hours': '450',
        'load_factor': '1.1',
        'zone_temp_avg': '27',
        'zone_humidity_avg': '55'
    }
    response = tester.post('/predict', data=form_data)
    assert response.status_code == 200
    assert b'Equipment Level: <span class="highlight">1</span>' in response.data
    assert b'HVAC System Level: <span class="highlight">1</span>' in response.data


def test_predict_invalid_input():
    tester = app.test_client()
    # Missing required field
    form_data = {
        'sensor_temp': '25',
        'sensor_pressure': '1.1',
        # 'sensor_humidity' missing
        'runtime_hours': '100',
        'load_factor': '0.8',
        'zone_temp_avg': '22',
        'zone_humidity_avg': '50'
    }
    response = tester.post('/predict', data=form_data)
    assert response.status_code == 400 or b'error' in response.data.lower()
