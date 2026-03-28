#!/usr/bin/env python3
"""
Real-time Alert Generator with SHAP Explanations
Generates SOC-friendly alerts with feature explanations for detected anomalies.
Supports both static and dynamic adaptive thresholds.
"""

import os
import argparse
import numpy as np
import pandas as pd
import torch
from torch import nn
import shap
from datetime import datetime
import json
from dynamic_threshold import DynamicThreshold


class TinyAE(nn.Module):
    def __init__(self, n_features, hidden_dim=32, bottleneck=8):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n_features, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, bottleneck),
            nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_features)
        )

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z)


def load_fl_model(npz_path, n_features):
    """Load FL model from .npz file"""
    model = TinyAE(n_features=n_features)
    params = np.load(npz_path)
    arrays = [params[f'arr_{i}'] for i in range(len(params.files))]
    state_dict = {}
    param_names = list(model.state_dict().keys())
    for name, array in zip(param_names, arrays):
        state_dict[name] = torch.tensor(array)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def reconstruction_error_fn(X):
    """Wrapper for SHAP to compute reconstruction errors"""
    X_tensor = torch.tensor(X, dtype=torch.float32)
    with torch.no_grad():
        recon = model(X_tensor)
        errors = ((X_tensor - recon) ** 2).mean(dim=1).numpy()
    return errors.reshape(-1, 1)


def generate_alert(sample_idx, sample_data, feature_names, recon_error, threshold, 
                   shap_values, device_name, severity="HIGH"):
    """
    Generate SOC analyst-friendly alert with SHAP explanation
    """
    # Get top 5 contributing features
    abs_shap = np.abs(shap_values)
    top_indices = np.argsort(abs_shap)[-5:][::-1]
    
    # Build alert
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    alert = {
        "timestamp": timestamp,
        "device": device_name,
        "alert_type": "Anomaly Detected",
        "severity": severity,
        "reconstruction_error": float(recon_error),
        "threshold": float(threshold),
        "confidence": float(min((recon_error / threshold - 1) * 100, 100)),
        "top_contributing_features": [],
        "recommended_actions": []
    }
    
    # Add feature explanations
    for idx in top_indices:
        feature_name = feature_names[idx]
        feature_value = float(sample_data[idx])
        shap_value = float(shap_values[idx])
        
        alert["top_contributing_features"].append({
            "feature": feature_name,
            "value": feature_value,
            "shap_contribution": shap_value,
            "impact": "increases anomaly score" if shap_value > 0 else "decreases anomaly score"
        })
    
    # Generate recommended actions based on top features
    top_feature = feature_names[top_indices[0]]
    
    if 'syn' in top_feature.lower():
        alert["attack_type"] = "Possible SYN Flood Attack"
        alert["recommended_actions"] = [
            "Check firewall logs for source IPs with excessive SYN packets",
            "Enable SYN cookies on affected device",
            "Implement rate limiting for TCP connections",
            "Investigate packet captures for incomplete handshakes"
        ]
    elif 'http' in top_feature.lower():
        alert["attack_type"] = "Possible HTTP-based Attack"
        alert["recommended_actions"] = [
            "Review web server logs for suspicious requests",
            "Check for SQL injection or XSS patterns",
            "Verify API endpoint abuse",
            "Enable WAF rules if not active"
        ]
    elif 'udp' in top_feature.lower() or 'dns' in top_feature.lower():
        alert["attack_type"] = "Possible UDP/DNS-based Attack"
        alert["recommended_actions"] = [
            "Check for DNS amplification attacks",
            "Review UDP flood patterns",
            "Verify DHCP request anomalies",
            "Implement DNS rate limiting"
        ]
    elif 'rst' in top_feature.lower():
        alert["attack_type"] = "Possible Connection Reset Attack"
        alert["recommended_actions"] = [
            "Investigate TCP RST packet sources",
            "Check for connection hijacking attempts",
            "Review firewall reset policies",
            "Analyze packet timing patterns"
        ]
    else:
        alert["attack_type"] = "Unknown Anomaly Pattern"
        alert["recommended_actions"] = [
            f"Investigate unusual {top_feature} values",
            "Review recent network configuration changes",
            "Check for device malfunction",
            "Consult with network security team"
        ]
    
    return alert


def format_alert_text(alert):
    """Format alert as readable text for SOC console"""
    lines = []
    lines.append("=" * 70)
    lines.append(f"SECURITY ALERT - {alert['severity']}")
    lines.append("=" * 70)
    lines.append(f"Timestamp:   {alert['timestamp']}")
    lines.append(f"Device:      {alert['device']}")
    lines.append(f"Alert Type:  {alert['alert_type']}")
    lines.append(f"Attack Type: {alert['attack_type']}")
    lines.append(f"Confidence:  {alert['confidence']:.1f}%")
    lines.append(f"Recon Error: {alert['reconstruction_error']:.6f} (threshold: {alert['threshold']:.6f})")
    lines.append("")
    lines.append("TOP CONTRIBUTING FEATURES:")
    lines.append("-" * 70)
    
    for i, feat in enumerate(alert['top_contributing_features'], 1):
        lines.append(f"{i}. {feat['feature']:<20s} = {feat['value']:<10.4f}")
        lines.append(f"   SHAP Impact: {feat['shap_contribution']:+.6f} ({feat['impact']})")
    
    lines.append("")
    lines.append("RECOMMENDED ACTIONS:")
    lines.append("-" * 70)
    for i, action in enumerate(alert['recommended_actions'], 1):
        lines.append(f"{i}. {action}")
    
    lines.append("=" * 70)
    lines.append("")
    
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fl_model", required=True, help="Path to FL model (.npz)")
    parser.add_argument("--test_data", required=True, help="Test CSV file")
    parser.add_argument("--device_name", required=True, help="Device name")
    parser.add_argument("--out_dir", default="outputs/alerts")
    parser.add_argument("--n_alerts", type=int, default=10, help="Number of alerts to generate")
    parser.add_argument("--n_background", type=int, default=50, help="Background samples for SHAP")
    parser.add_argument("--dynamic_threshold", action="store_true", help="Enable dynamic adaptive threshold")
    parser.add_argument("--threshold_strategy", default="hybrid", choices=["ema", "sliding", "adaptive", "hybrid"], 
                        help="Dynamic threshold strategy")
    parser.add_argument("--threshold_alpha", type=float, default=0.1, help="EMA decay factor (0-1)")
    parser.add_argument("--threshold_window", type=int, default=100, help="Sliding window size")
    args = parser.parse_args()
    
    os.makedirs(args.out_dir, exist_ok=True)
    
    print(f"\n{'='*70}")
    print(f"Real-time Alert Generator - {args.device_name}")
    print(f"{'='*70}\n")
    
    # Load test data
    print("Loading test data...")
    df = pd.read_csv(args.test_data)
    y = df["label"].values
    feature_cols = [c for c in df.columns if c not in ("label", "device_id")]
    X = df[feature_cols].values.astype(np.float32)
    
    print(f"Test samples: {len(X)}")
    
    # Load FL model
    print("Loading FL model...")
    global model
    model = load_fl_model(args.fl_model, len(feature_cols))
    
    # Compute reconstruction errors
    print("Computing reconstruction errors...")
    X_tensor = torch.tensor(X, dtype=torch.float32)
    with torch.no_grad():
        recon = model(X_tensor)
        recon_errors = ((X_tensor - recon) ** 2).mean(dim=1).numpy()
    
    # Compute initial threshold (static baseline)
    benign_errors = recon_errors[y == 0]
    initial_threshold = np.percentile(benign_errors, 97.0) if len(benign_errors) > 0 else np.percentile(recon_errors, 97.0)
    
    # Initialize dynamic threshold if enabled
    if args.dynamic_threshold:
        print(f"\n{'='*70}")
        print(f"DYNAMIC THRESHOLD ENABLED - Strategy: {args.threshold_strategy}")
        print(f"{'='*70}")
        threshold_manager = DynamicThreshold(
            device_id=args.device_name,
            initial_threshold=initial_threshold,
            strategy=args.threshold_strategy,
            window_size=args.threshold_window,
            alpha=args.threshold_alpha,
            history_file=f"outputs/thresholds/threshold_history_{args.device_name}.json"
        )
        
        # Process samples sequentially to adapt threshold
        anomaly_indices = []
        threshold_values = []
        
        for idx in range(len(recon_errors)):
            current_threshold = threshold_manager.get_threshold()
            threshold_values.append(current_threshold)
            
            if recon_errors[idx] > current_threshold:
                anomaly_indices.append(idx)
                # Update with anomaly flag
                threshold_manager.update(recon_errors[idx], is_anomaly=True)
            else:
                # Update as benign
                threshold_manager.update(recon_errors[idx], is_anomaly=False)
        
        anomaly_indices = np.array(anomaly_indices)
        threshold = threshold_manager.get_threshold()  # Final adapted threshold
        
        # Save threshold history
        threshold_manager.save_history()
        
        # Print adaptation statistics
        stats = threshold_manager.get_statistics()
        print(f"\nDynamic Threshold Statistics:")
        print(f"  Initial threshold: {stats['initial_threshold']:.6f}")
        print(f"  Final threshold: {stats['current_threshold']:.6f}")
        print(f"  Adaptation range: [{stats.get('threshold_min', 0):.6f}, {stats.get('threshold_max', 0):.6f}]")
        print(f"  Total adaptations: {stats['adaptation_count']}")
        print(f"  Samples processed: {stats['total_samples']}")
        
    else:
        # Static threshold (original behavior)
        threshold = initial_threshold
        anomaly_mask = recon_errors > threshold
        anomaly_indices = np.where(anomaly_mask)[0]
    
    print(f"\nThreshold: {threshold:.6f}")
    print(f"Detected anomalies: {len(anomaly_indices)}")
    
    if len(anomaly_indices) == 0:
        print("No anomalies detected. Exiting.")
        return
    
    # Select top anomalies (highest reconstruction error)
    top_anomalies = anomaly_indices[np.argsort(recon_errors[anomaly_indices])[-args.n_alerts:]][::-1]
    
    print(f"\nGenerating alerts for top {len(top_anomalies)} anomalies...")
    
    # Prepare SHAP explainer
    benign_indices = np.where(y == 0)[0]
    if len(benign_indices) >= args.n_background:
        background_indices = np.random.choice(benign_indices, args.n_background, replace=False)
    else:
        background_indices = np.random.choice(len(X), args.n_background, replace=False)
    
    X_background = X[background_indices]
    explainer = shap.KernelExplainer(reconstruction_error_fn, X_background)
    
    # Generate alerts
    all_alerts = []
    
    for i, idx in enumerate(top_anomalies, 1):
        print(f"  Explaining sample {i}/{len(top_anomalies)}...", end="\r")
        
        # Get SHAP values for this sample
        X_sample = X[idx:idx+1]
        shap_values_raw = explainer.shap_values(X_sample, silent=True)
        shap_values = shap_values_raw[0][0] if isinstance(shap_values_raw, list) else shap_values_raw[0]
        
        # Determine severity
        error_ratio = recon_errors[idx] / threshold
        if error_ratio > 3:
            severity = "CRITICAL"
        elif error_ratio > 2:
            severity = "HIGH"
        else:
            severity = "MEDIUM"
        
        # Generate alert
        alert = generate_alert(
            idx, X[idx], feature_cols, recon_errors[idx], 
            threshold, shap_values, args.device_name, severity
        )
        
        all_alerts.append(alert)
    
    print(f"\n\n{'='*70}")
    print(f"Generated {len(all_alerts)} alerts")
    print(f"{'='*70}\n")
    
    # Save alerts
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # 1. JSON format (for SIEM integration)
    json_file = os.path.join(args.out_dir, f"alerts_{args.device_name}_{timestamp_str}.json")
    with open(json_file, 'w') as f:
        json.dump(all_alerts, f, indent=2)
    print(f"Saved JSON alerts: {json_file}")
    
    # 2. Text format (for SOC console)
    text_file = os.path.join(args.out_dir, f"alerts_{args.device_name}_{timestamp_str}.txt")
    with open(text_file, 'w', encoding='utf-8') as f:
        for alert in all_alerts:
            f.write(format_alert_text(alert))
            f.write("\n\n")
    print(f"Saved text alerts: {text_file}")
    
    # 3. Display first 2 alerts to console
    print("\n" + "="*70)
    print("SAMPLE ALERTS (first 2):")
    print("="*70 + "\n")
    for alert in all_alerts[:2]:
        print(format_alert_text(alert))
    
    print(f"\n[OK] Alert generation complete!")


if __name__ == "__main__":
    main()
