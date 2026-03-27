"""
Visualization tools for forecasting results
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import json
import os

def plot_forecast_results(predictions, actual, title="Failure Forecast", 
                         time_step_minutes=5, save_path=None):
    """
    Plot forecasted vs actual failures
    
    Args:
        predictions: Array of predicted probabilities (forecast_horizon,)
        actual: Array of actual failure values (forecast_horizon,)
        title: Plot title
        time_step_minutes: Minutes per time step
        save_path: Path to save plot (optional)
    """
    forecast_horizon = len(predictions)
    time_points = [(i + 1) * time_step_minutes for i in range(forecast_horizon)]
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
    
    # Plot 1: Probability curve
    ax1.plot(time_points, predictions, 'b-', linewidth=2, label='Predicted Probability')
    ax1.axhline(y=0.5, color='r', linestyle='--', label='Threshold (0.5)')
    ax1.fill_between(time_points, 0, predictions, alpha=0.3)
    ax1.set_xlabel('Time (minutes ahead)', fontsize=12)
    ax1.set_ylabel('Failure Probability', fontsize=12)
    ax1.set_title(f'{title} - Probability Over Time', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(-0.05, 1.05)
    
    # Plot 2: Binary predictions vs actual
    predicted_binary = (predictions > 0.5).astype(int)
    
    ax2.step(time_points, actual, 'g-', linewidth=2, label='Actual Failure', where='post')
    ax2.step(time_points, predicted_binary, 'b--', linewidth=2, label='Predicted Failure', where='post')
    ax2.fill_between(time_points, 0, actual, alpha=0.3, color='green', step='post')
    ax2.fill_between(time_points, 0, predicted_binary, alpha=0.2, color='blue', step='post')
    ax2.set_xlabel('Time (minutes ahead)', fontsize=12)
    ax2.set_ylabel('Failure State', fontsize=12)
    ax2.set_title('Binary Predictions vs Actual', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(-0.1, 1.3)
    ax2.set_yticks([0, 1])
    ax2.set_yticklabels(['Normal', 'Failure'])
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_training_history(history_dict, save_path=None):
    """
    Plot training history (loss and accuracy)
    
    Args:
        history_dict: Dictionary with 'loss', 'val_loss', 'accuracy', 'val_accuracy'
        save_path: Path to save plot (optional)
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot loss
    ax1.plot(history_dict['loss'], 'b-', label='Training Loss', linewidth=2)
    ax1.plot(history_dict['val_loss'], 'r-', label='Validation Loss', linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Model Loss Over Training', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot accuracy
    ax2.plot(history_dict['accuracy'], 'b-', label='Training Accuracy', linewidth=2)
    ax2.plot(history_dict['val_accuracy'], 'r-', label='Validation Accuracy', linewidth=2)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy', fontsize=12)
    ax2.set_title('Model Accuracy Over Training', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_time_to_failure_distribution(ttf_values, save_path=None):
    """
    Plot distribution of time-to-failure predictions
    
    Args:
        ttf_values: List of time-to-failure values in hours
        save_path: Path to save plot
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Histogram
    ax1.hist(ttf_values, bins=30, edgecolor='black', alpha=0.7)
    ax1.axvline(np.mean(ttf_values), color='r', linestyle='--', 
               linewidth=2, label=f'Mean: {np.mean(ttf_values):.2f}h')
    ax1.axvline(np.median(ttf_values), color='g', linestyle='--',
               linewidth=2, label=f'Median: {np.median(ttf_values):.2f}h')
    ax1.set_xlabel('Time to Failure (hours)', fontsize=12)
    ax1.set_ylabel('Frequency', fontsize=12)
    ax1.set_title('Time-to-Failure Distribution', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Cumulative distribution
    sorted_ttf = np.sort(ttf_values)
    cumulative = np.arange(1, len(sorted_ttf) + 1) / len(sorted_ttf)
    ax2.plot(sorted_ttf, cumulative, 'b-', linewidth=2)
    ax2.set_xlabel('Time to Failure (hours)', fontsize=12)
    ax2.set_ylabel('Cumulative Probability', fontsize=12)
    ax2.set_title('Cumulative Time-to-Failure Distribution', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    # Add percentile lines
    for percentile in [25, 50, 75]:
        value = np.percentile(ttf_values, percentile)
        ax2.axvline(value, color='r', linestyle=':', alpha=0.5)
        ax2.text(value, 0.5, f'{percentile}th', rotation=90, va='center')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_model_comparison(metrics_dict, save_path=None):
    """
    Compare metrics across different models
    
    Args:
        metrics_dict: Dict with model names as keys and metrics dicts as values
        save_path: Path to save plot
    """
    models = list(metrics_dict.keys())
    metrics = ['accuracy', 'precision', 'recall', 'f1_score']
    
    x = np.arange(len(metrics))
    width = 0.25
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12']
    
    for idx, (model_name, model_metrics) in enumerate(metrics_dict.items()):
        values = [model_metrics.get(metric, 0) for metric in metrics]
        offset = width * (idx - len(models) / 2 + 0.5)
        bars = ax.bar(x + offset, values, width, label=model_name.capitalize(), 
                     color=colors[idx % len(colors)], alpha=0.8)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2., height,
                   f'{height:.3f}', ha='center', va='bottom', fontsize=9)
    
    ax.set_xlabel('Metrics', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace('_', ' ').title() for m in metrics])
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim(0, 1.1)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def visualize_all_metrics(models_dir='models', output_dir='visualizations'):
    """
    Create all visualizations from saved model metrics
    
    Args:
        models_dir: Directory containing model metrics files
        output_dir: Directory to save visualizations
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Load all metrics
    metrics_files = {
        'sensor': 'forecast_sensor_metrics.json',
        'equipment': 'forecast_equipment_metrics.json',
        'system': 'forecast_system_metrics.json'
    }
    
    all_metrics = {}
    for model_name, filename in metrics_files.items():
        filepath = os.path.join(models_dir, filename)
        if not os.path.exists(filepath):
            filepath = filename  # Try current directory
        
        if os.path.exists(filepath):
            with open(filepath, 'r') as f:
                all_metrics[model_name] = json.load(f)
    
    if all_metrics:
        plot_model_comparison(
            all_metrics,
            save_path=os.path.join(output_dir, 'model_comparison.png')
        )
        print(f"\n✓ Created model comparison visualization")
    else:
        print("\n⚠ No metrics files found. Run training first.")


if __name__ == '__main__':
    print("Creating visualizations from saved metrics...")
    visualize_all_metrics()
    print("\nVisualization complete!")
