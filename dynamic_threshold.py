#!/usr/bin/env python3
"""
Dynamic Threshold Module for Adaptive Anomaly Detection
Implements multiple adaptive thresholding strategies for IoMT intrusion detection
"""

import numpy as np
import json
import os
from datetime import datetime
from collections import deque
from typing import Dict, List, Optional, Tuple


class DynamicThreshold:
    """
    Adaptive threshold manager with multiple strategies:
    - Sliding Window: Adapts based on recent reconstruction errors
    - Exponential Moving Average (EMA): Smooth adaptation with decay
    - Time-Based: Adjusts based on time-of-day patterns
    - Adaptive Percentile: Dynamic percentile adjustment
    """
    
    def __init__(
        self, 
        device_id: str,
        initial_threshold: float,
        strategy: str = "ema",
        window_size: int = 100,
        alpha: float = 0.1,
        percentile: float = 97.0,
        history_file: Optional[str] = None
    ):
        """
        Initialize dynamic threshold manager
        
        Args:
            device_id: Device identifier (e.g., ECG-1)
            initial_threshold: Initial threshold value (from training benign data)
            strategy: 'ema', 'sliding', 'adaptive', or 'hybrid'
            window_size: Size of sliding window for recent errors
            alpha: EMA decay factor (0 < alpha <= 1, smaller = slower adaptation)
            percentile: Percentile for threshold calculation
            history_file: Path to save/load threshold history
        """
        self.device_id = device_id
        self.strategy = strategy
        self.window_size = window_size
        self.alpha = alpha
        self.percentile = percentile
        
        # Current threshold
        self.current_threshold = initial_threshold
        self.initial_threshold = initial_threshold
        
        # History tracking
        self.error_history = deque(maxlen=window_size)
        self.threshold_history = []
        self.benign_buffer = deque(maxlen=window_size)  # Store likely benign errors
        
        # Time-based patterns
        self.hourly_thresholds = {}  # Hour -> threshold mapping
        
        # Statistics
        self.total_samples = 0
        self.adaptation_count = 0
        
        # Persistence
        self.history_file = history_file or f"outputs/thresholds/threshold_history_{device_id}.json"
        self.load_history()
        
        print(f"[DynamicThreshold {device_id}] Initialized with strategy: {strategy}")
        print(f"[DynamicThreshold {device_id}] Initial threshold: {initial_threshold:.6f}")
    
    def update(self, reconstruction_error: float, is_anomaly: bool = False) -> float:
        """
        Update threshold based on new reconstruction error
        
        Args:
            reconstruction_error: Current sample's reconstruction error
            is_anomaly: Whether this sample is confirmed anomaly (for selective updates)
        
        Returns:
            Updated threshold value
        """
        self.total_samples += 1
        self.error_history.append(reconstruction_error)
        
        # Store likely benign samples (below current threshold) for adaptive learning
        if not is_anomaly and reconstruction_error < self.current_threshold:
            self.benign_buffer.append(reconstruction_error)
        
        # Apply strategy-specific updates
        if self.strategy == "ema":
            self.current_threshold = self._update_ema()
        elif self.strategy == "sliding":
            self.current_threshold = self._update_sliding_window()
        elif self.strategy == "adaptive":
            self.current_threshold = self._update_adaptive_percentile()
        elif self.strategy == "hybrid":
            self.current_threshold = self._update_hybrid()
        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")
        
        # Apply safety bounds (prevent extreme drift)
        self.current_threshold = self._apply_bounds(self.current_threshold)
        
        # Track history
        self.threshold_history.append({
            "timestamp": datetime.now().isoformat(),
            "threshold": float(self.current_threshold),
            "error": float(reconstruction_error),
            "sample_count": self.total_samples
        })
        
        self.adaptation_count += 1
        
        return self.current_threshold
    
    def _update_ema(self) -> float:
        """Exponential Moving Average of benign errors"""
        if len(self.benign_buffer) < 10:
            return self.current_threshold
        
        # Calculate EMA on benign errors
        benign_mean = np.mean(list(self.benign_buffer))
        benign_std = np.std(list(self.benign_buffer))
        
        # New threshold: mean + 3*std (covers ~99.7% of benign)
        new_threshold = benign_mean + 3 * benign_std
        
        # Smooth update with EMA
        return self.alpha * new_threshold + (1 - self.alpha) * self.current_threshold
    
    def _update_sliding_window(self) -> float:
        """Sliding window percentile of recent errors"""
        if len(self.benign_buffer) < 20:
            return self.current_threshold
        
        # Use benign buffer for threshold calculation
        return np.percentile(list(self.benign_buffer), self.percentile)
    
    def _update_adaptive_percentile(self) -> float:
        """Adaptive percentile adjustment based on anomaly rate"""
        if len(self.error_history) < 50:
            return self.current_threshold
        
        # Calculate recent anomaly rate
        recent_errors = list(self.error_history)
        anomaly_rate = np.mean(np.array(recent_errors) > self.current_threshold)
        
        # Adjust percentile based on anomaly rate
        # If too many anomalies (>10%), increase threshold
        # If too few (<1%), decrease threshold
        if anomaly_rate > 0.10:
            adjusted_percentile = min(self.percentile + 1, 99.5)
        elif anomaly_rate < 0.01 and self.percentile > 90:
            adjusted_percentile = max(self.percentile - 0.5, 90.0)
        else:
            adjusted_percentile = self.percentile
        
        self.percentile = adjusted_percentile
        
        # Use benign buffer if available, otherwise all recent errors
        data = list(self.benign_buffer) if len(self.benign_buffer) > 20 else recent_errors
        return np.percentile(data, adjusted_percentile)
    
    def _update_hybrid(self) -> float:
        """Hybrid approach: combine EMA and adaptive percentile"""
        if len(self.error_history) < 20:
            return self.current_threshold
        
        # Get both estimates
        ema_threshold = self._update_ema()
        adaptive_threshold = self._update_adaptive_percentile()
        
        # Weighted average (favor EMA for stability)
        return 0.7 * ema_threshold + 0.3 * adaptive_threshold
    
    def _apply_bounds(self, threshold: float) -> float:
        """Apply safety bounds to prevent extreme drift"""
        min_threshold = self.initial_threshold * 0.5  # Not less than 50% of initial
        max_threshold = self.initial_threshold * 3.0  # Not more than 300% of initial
        
        return np.clip(threshold, min_threshold, max_threshold)
    
    def get_threshold(self) -> float:
        """Get current threshold value"""
        return self.current_threshold
    
    def get_time_based_threshold(self, hour: Optional[int] = None) -> float:
        """Get time-of-day adjusted threshold"""
        if hour is None:
            hour = datetime.now().hour
        
        # If we have learned pattern for this hour, use it
        if hour in self.hourly_thresholds:
            return self.hourly_thresholds[hour]
        
        return self.current_threshold
    
    def update_hourly_pattern(self, hour: int, threshold: float):
        """Update time-based threshold pattern"""
        self.hourly_thresholds[hour] = threshold
    
    def get_statistics(self) -> Dict:
        """Get threshold statistics"""
        history_values = [h['threshold'] for h in self.threshold_history[-100:]]
        
        stats = {
            "device_id": self.device_id,
            "strategy": self.strategy,
            "current_threshold": float(self.current_threshold),
            "initial_threshold": float(self.initial_threshold),
            "total_samples": self.total_samples,
            "adaptation_count": self.adaptation_count,
            "error_history_size": len(self.error_history),
            "benign_buffer_size": len(self.benign_buffer)
        }
        
        if history_values:
            stats.update({
                "threshold_mean": float(np.mean(history_values)),
                "threshold_std": float(np.std(history_values)),
                "threshold_min": float(np.min(history_values)),
                "threshold_max": float(np.max(history_values))
            })
        
        return stats
    
    def save_history(self):
        """Save threshold history to file"""
        os.makedirs(os.path.dirname(self.history_file), exist_ok=True)
        
        data = {
            "device_id": self.device_id,
            "strategy": self.strategy,
            "initial_threshold": float(self.initial_threshold),
            "current_threshold": float(self.current_threshold),
            "statistics": self.get_statistics(),
            "history": self.threshold_history[-1000:]  # Keep last 1000 entries
        }
        
        with open(self.history_file, 'w') as f:
            json.dump(data, f, indent=2)
        
        print(f"[DynamicThreshold {self.device_id}] History saved to {self.history_file}")
    
    def load_history(self):
        """Load threshold history from file"""
        if os.path.exists(self.history_file):
            try:
                with open(self.history_file, 'r') as f:
                    data = json.load(f)
                
                self.current_threshold = data.get('current_threshold', self.current_threshold)
                self.threshold_history = data.get('history', [])
                self.total_samples = data.get('statistics', {}).get('total_samples', 0)
                self.adaptation_count = data.get('statistics', {}).get('adaptation_count', 0)
                
                print(f"[DynamicThreshold {self.device_id}] Loaded history from {self.history_file}")
                print(f"[DynamicThreshold {self.device_id}] Resumed at threshold: {self.current_threshold:.6f}")
            except Exception as e:
                print(f"[DynamicThreshold {self.device_id}] Could not load history: {e}")
    
    def reset(self):
        """Reset to initial threshold"""
        self.current_threshold = self.initial_threshold
        self.error_history.clear()
        self.benign_buffer.clear()
        self.threshold_history.clear()
        self.total_samples = 0
        self.adaptation_count = 0
        print(f"[DynamicThreshold {self.device_id}] Reset to initial threshold: {self.initial_threshold:.6f}")


def compare_strategies(
    errors: np.ndarray,
    labels: np.ndarray,
    initial_threshold: float,
    device_id: str = "test"
) -> Dict:
    """
    Compare different dynamic threshold strategies
    
    Args:
        errors: Array of reconstruction errors
        labels: True labels (0=benign, 1=attack)
        initial_threshold: Initial static threshold
        device_id: Device identifier
    
    Returns:
        Dictionary with comparison results
    """
    strategies = {
        "static": None,
        "ema": DynamicThreshold(device_id, initial_threshold, strategy="ema", alpha=0.1),
        "sliding": DynamicThreshold(device_id, initial_threshold, strategy="sliding", window_size=100),
        "adaptive": DynamicThreshold(device_id, initial_threshold, strategy="adaptive"),
        "hybrid": DynamicThreshold(device_id, initial_threshold, strategy="hybrid")
    }
    
    results = {}
    
    for strategy_name, threshold_manager in strategies.items():
        if strategy_name == "static":
            # Static threshold
            predictions = (errors > initial_threshold).astype(int)
            used_threshold = initial_threshold
        else:
            # Dynamic threshold
            predictions = np.zeros_like(labels)
            for i, error in enumerate(errors):
                current_threshold = threshold_manager.get_threshold()
                predictions[i] = 1 if error > current_threshold else 0
                
                # Update threshold (assume non-detected samples are benign)
                is_detected = predictions[i] == 1
                threshold_manager.update(error, is_anomaly=is_detected)
            
            used_threshold = threshold_manager.get_threshold()
        
        # Calculate metrics
        tp = np.sum((predictions == 1) & (labels == 1))
        fp = np.sum((predictions == 1) & (labels == 0))
        tn = np.sum((predictions == 0) & (labels == 0))
        fn = np.sum((predictions == 0) & (labels == 1))
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        accuracy = (tp + tn) / len(labels)
        
        results[strategy_name] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
            "accuracy": float(accuracy),
            "true_positives": int(tp),
            "false_positives": int(fp),
            "true_negatives": int(tn),
            "false_negatives": int(fn),
            "final_threshold": float(used_threshold)
        }
    
    return results


if __name__ == "__main__":
    # Example usage
    print("\n=== Dynamic Threshold Module ===\n")
    
    # Simulate some data
    np.random.seed(42)
    benign_errors = np.random.normal(0.02, 0.005, 100)
    attack_errors = np.random.normal(0.08, 0.02, 20)
    
    errors = np.concatenate([benign_errors, attack_errors])
    labels = np.concatenate([np.zeros(100), np.ones(20)])
    
    initial_threshold = np.percentile(benign_errors, 97.0)
    
    print(f"Initial threshold (97th percentile): {initial_threshold:.6f}\n")
    
    # Compare strategies
    results = compare_strategies(errors, labels, initial_threshold, "test-device")
    
    print("\n=== Strategy Comparison ===\n")
    for strategy, metrics in results.items():
        print(f"{strategy.upper()}:")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall: {metrics['recall']:.4f}")
        print(f"  F1-Score: {metrics['f1_score']:.4f}")
        print(f"  Accuracy: {metrics['accuracy']:.4f}")
        print(f"  Final Threshold: {metrics['final_threshold']:.6f}")
        print()
