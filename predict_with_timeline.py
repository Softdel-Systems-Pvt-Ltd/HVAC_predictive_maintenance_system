"""
Advanced Predictive Maintenance with Multi-Horizon Forecasting
Demonstrates predictions at multiple time intervals: 1h, 3h, 6h, 12h, 24h
"""

import numpy as np
import pandas as pd
import yaml
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import json

from src.data_processor import HVACDataProcessor
from src.lstm_predictor import HVACLSTMPredictor

def predict_with_timeline(data_path, output_json='prediction_timeline.json'):
    """
    Run predictions with multiple time horizons and visualize results.
    
    Args:
        data_path: Path to input CSV file
        output_json: Path to save JSON results
    """
    print("="*80)
    print("🔮 MULTI-HORIZON PREDICTIVE MAINTENANCE ANALYSIS")
    print("="*80)
    
    # Load configuration
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Initialize processor
    processor = HVACDataProcessor()
    
    # Load data
    print(f"\n📂 Loading data from: {data_path}")
    df = pd.read_csv(data_path, sep=';')
    
    # Process data
    processor.timestamp_col = 'Timestamp'
    df['Timestamp'] = pd.to_datetime(df['Timestamp'], utc=True)
    
    print("🔧 Engineering features...")
    df_processed = processor.engineer_features(df)
    df_processed = processor.handle_missing_values(df_processed)
    
    # Select features
    important_features = [
        'T_Supply', 'T_Return', 'SP_Return', 'T_Saturation', 'T_Outdoor',
        'RH_Supply', 'RH_Return', 'RH_Outdoor', 'Energy', 'Power',
        'temp_diff', 'humidity_diff', 'hour_sin', 'hour_cos',
        'day_sin', 'day_cos', 'is_weekend', 'is_business_hours'
    ]
    available_features = [f for f in important_features if f in df_processed.columns]
    
    # Load scaler
    import joblib
    scaler = joblib.load('models/scalers/data_scaler.pkl')
    
    # Prepare sequence
    sequence_length = config['processing']['sequence_length']
    recent_data = df_processed[available_features].tail(sequence_length)
    X = scaler.transform(recent_data.values)
    X = X.reshape(1, sequence_length, len(available_features))
    
    # Load LSTM model
    print("\n🤖 Loading LSTM model...")
    lstm_predictor = HVACLSTMPredictor()
    lstm_predictor.load_model()
    
    # =========================================================================
    # PREDICTIONS
    # =========================================================================
    
    print("\n" + "="*80)
    print("📊 GENERATING PREDICTIONS")
    print("="*80)
    
    # 1. Current state
    print("\n1️⃣ Current State Analysis")
    current_prob = lstm_predictor.predict_failure_probability(X)[0][0]
    print(f"   Current Failure Probability: {current_prob*100:.2f}%")
    
    # 2. Multi-horizon predictions
    print("\n2️⃣ Multi-Horizon Forecast")
    horizons = [1, 3, 6, 12, 24, 48, 72]  # Extended to 3 days
    multi_horizon = lstm_predictor.predict_multi_horizon(X, horizons=horizons)
    
    print(f"   {'Hours Ahead':<12} {'Probability':<15} {'Risk Level':<12} {'Action'}")
    print(f"   {'-'*12} {'-'*15} {'-'*12} {'-'*50}")
    for horizon, data in multi_horizon.items():
        prob = data['failure_probability'] * 100
        risk = data['risk_level']
        action = data['recommended_action'][:47] + "..."
        print(f"   {horizon:<12} {prob:>6.2f}%{' '*8} {risk:<12} {action}")
    
    # 3. Degradation trend
    print("\n3️⃣ Degradation Trend Analysis (Next 24 hours)")
    trend = lstm_predictor.predict_degradation_trend(X, n_steps=96)  # 24 hours
    
    # 4. Remaining Useful Life
    print("\n4️⃣ Remaining Useful Life (RUL) Estimation")
    rul = lstm_predictor.estimate_remaining_useful_life(X, failure_threshold=0.7)
    print(f"   RUL: {rul['rul_hours']} hours")
    print(f"   Status: {rul['status']}")
    print(f"   Confidence: {rul['confidence']}")
    print(f"   Message: {rul['message']}")
    
    # =========================================================================
    # SAVE RESULTS
    # =========================================================================
    
    results = {
        'timestamp': datetime.now().isoformat(),
        'data_source': data_path,
        'current_state': {
            'failure_probability': float(current_prob),
            'risk_level': lstm_predictor._get_risk_level(current_prob)
        },
        'multi_horizon_forecast': {
            k: {**v, 'failure_probability': float(v['failure_probability'])}
            for k, v in multi_horizon.items()
        },
        'degradation_trend': {
            'time_steps': trend['time_steps'],
            'probabilities': [float(p) for p in trend['probabilities']],
            'duration_hours': trend['total_duration_hours']
        },
        'remaining_useful_life': rul
    }
    
    with open(output_json, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n💾 Results saved to: {output_json}")
    
    # =========================================================================
    # VISUALIZATION
    # =========================================================================
    
    print("\n📈 Generating visualizations...")
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Multi-Horizon Predictive Maintenance Analysis', fontsize=16, fontweight='bold')
    
    # Plot 1: Multi-Horizon Forecast
    ax1 = axes[0, 0]
    hours = [data['hours_ahead'] for data in multi_horizon.values()]
    probs = [data['failure_probability'] * 100 for data in multi_horizon.values()]
    colors = ['green' if p < 40 else 'yellow' if p < 60 else 'orange' if p < 80 else 'red' for p in probs]
    
    bars = ax1.bar(range(len(hours)), probs, color=colors, alpha=0.7, edgecolor='black')
    ax1.set_xticks(range(len(hours)))
    ax1.set_xticklabels([f'{h}h' for h in hours])
    ax1.set_ylabel('Failure Probability (%)', fontweight='bold')
    ax1.set_xlabel('Time Horizon', fontweight='bold')
    ax1.set_title('Failure Probability Forecast by Time Horizon')
    ax1.axhline(y=70, color='red', linestyle='--', label='Critical Threshold (70%)', linewidth=2)
    ax1.axhline(y=40, color='orange', linestyle='--', label='Warning Threshold (40%)', linewidth=1.5)
    ax1.legend()
    ax1.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for i, (bar, prob) in enumerate(zip(bars, probs)):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{prob:.1f}%', ha='center', va='bottom', fontweight='bold')
    
    # Plot 2: Degradation Trend
    ax2 = axes[0, 1]
    time_hours = [t * 0.25 for t in trend['time_steps']]
    trend_probs = [p * 100 for p in trend['probabilities']]
    
    ax2.plot(time_hours, trend_probs, linewidth=2, marker='o', markersize=3, color='blue')
    ax2.fill_between(time_hours, trend_probs, alpha=0.3, color='blue')
    ax2.axhline(y=70, color='red', linestyle='--', label='Failure Threshold', linewidth=2)
    ax2.set_xlabel('Hours Ahead', fontweight='bold')
    ax2.set_ylabel('Failure Probability (%)', fontweight='bold')
    ax2.set_title('Equipment Degradation Trend (24h)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Risk Level Distribution
    ax3 = axes[1, 0]
    risk_levels = [data['risk_level'] for data in multi_horizon.values()]
    risk_counts = pd.Series(risk_levels).value_counts()
    risk_colors = {'LOW': 'green', 'MEDIUM': 'yellow', 'HIGH': 'orange', 'CRITICAL': 'red'}
    
    wedges, texts, autotexts = ax3.pie(
        risk_counts.values,
        labels=risk_counts.index,
        autopct='%1.1f%%',
        colors=[risk_colors.get(level, 'gray') for level in risk_counts.index],
        startangle=90,
        textprops={'fontweight': 'bold'}
    )
    ax3.set_title('Risk Level Distribution Across Horizons')
    
    # Plot 4: Summary Table
    ax4 = axes[1, 1]
    ax4.axis('off')
    
    summary_data = [
        ['Metric', 'Value', 'Status'],
        ['Current Probability', f"{current_prob*100:.1f}%", lstm_predictor._get_risk_level(current_prob)],
        ['RUL (hours)', f"{rul['rul_hours']}", rul['status']],
        ['Confidence', rul['confidence'], ''],
        ['1h Forecast', f"{multi_horizon['1h']['failure_probability']*100:.1f}%", multi_horizon['1h']['risk_level']],
        ['24h Forecast', f"{multi_horizon['24h']['failure_probability']*100:.1f}%", multi_horizon['24h']['risk_level']],
        ['Peak Trend Prob', f"{max(trend_probs):.1f}%", ''],
    ]
    
    table = ax4.table(cellText=summary_data, cellLoc='left', loc='center',
                     colWidths=[0.4, 0.3, 0.3])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    
    # Style header row
    for i in range(3):
        table[(0, i)].set_facecolor('#4CAF50')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Color status cells
    for i in range(1, len(summary_data)):
        status = summary_data[i][2]
        if status in ['CRITICAL', 'HIGH']:
            table[(i, 2)].set_facecolor('#ffcccc')
        elif status in ['MEDIUM', 'WARNING', 'MONITOR']:
            table[(i, 2)].set_facecolor('#fff4cc')
        elif status in ['LOW', 'NORMAL']:
            table[(i, 2)].set_facecolor('#ccffcc')
    
    ax4.set_title('Summary Metrics', fontweight='bold', pad=20)
    
    plt.tight_layout()
    
    # Save plot
    plot_path = 'multi_horizon_predictions.png'
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"📊 Visualization saved to: {plot_path}")
    
    plt.show()
    
    # =========================================================================
    # RECOMMENDATIONS
    # =========================================================================
    
    print("\n" + "="*80)
    print("💡 MAINTENANCE RECOMMENDATIONS")
    print("="*80)
    
    if current_prob > 0.8:
        print("\n🚨 CRITICAL PRIORITY:")
        print("   - Immediate shutdown and inspection required")
        print("   - Contact emergency maintenance team")
        print(f"   - Estimated time remaining: {rul['rul_hours']} hours")
    elif current_prob > 0.6:
        print("\n⚠️  HIGH PRIORITY:")
        print("   - Schedule maintenance within 6-12 hours")
        print("   - Prepare replacement parts")
        print("   - Monitor system every hour")
    elif current_prob > 0.4:
        print("\n📋 MEDIUM PRIORITY:")
        print("   - Plan maintenance within 24-48 hours")
        print("   - Continue regular monitoring")
        print("   - Review recent performance data")
    else:
        print("\n✅ LOW PRIORITY:")
        print("   - System operating within normal parameters")
        print("   - Continue routine maintenance schedule")
    
    print("\n" + "="*80)
    print("✅ ANALYSIS COMPLETE")
    print("="*80)
    
    return results


if __name__ == "__main__":
    import sys
    
    # Get input file
    if len(sys.argv) > 1:
        data_path = sys.argv[1]
    else:
        data_path = 'test_data_faulty.csv'
    
    print(f"\n🔍 Analyzing: {data_path}")
    results = predict_with_timeline(data_path)
