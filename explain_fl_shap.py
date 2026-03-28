#!/usr/bin/env python3
"""
SHAP Explainability for FL Anomaly Detection Model
Explains which features contribute most to anomaly detection decisions.
"""

import os
import argparse
import numpy as np
import pandas as pd
import torch
from torch import nn
import shap
import matplotlib.pyplot as plt
import json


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
    
    # Extract arrays from npz
    arrays = [params[f'arr_{i}'] for i in range(len(params.files))]
    
    # Load into model
    state_dict = {}
    param_names = list(model.state_dict().keys())
    for name, array in zip(param_names, arrays):
        state_dict[name] = torch.tensor(array)
    
    model.load_state_dict(state_dict)
    model.eval()
    return model


def reconstruction_error_fn(X):
    """
    Wrapper function that returns reconstruction error for SHAP.
    Higher error = more likely to be anomaly.
    """
    X_tensor = torch.tensor(X, dtype=torch.float32)
    with torch.no_grad():
        recon = model(X_tensor)
        errors = ((X_tensor - recon) ** 2).mean(dim=1).numpy()
    return errors.reshape(-1, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fl_model", required=True, help="Path to FL model (.npz)")
    parser.add_argument("--test_data", required=True, help="Test CSV file for a device")
    parser.add_argument("--device_name", required=True, help="Device name (e.g., ECG-1)")
    parser.add_argument("--out_dir", default="outputs/shap")
    parser.add_argument("--n_samples", type=int, default=500, help="Number of samples to explain")
    parser.add_argument("--n_background", type=int, default=100, help="Background samples for SHAP")
    args = parser.parse_args()
    
    os.makedirs(args.out_dir, exist_ok=True)
    
    print(f"\n{'='*60}")
    print(f"SHAP Explainability for FL Model - {args.device_name}")
    print(f"{'='*60}\n")
    
    # Load test data
    print("Loading test data...")
    df = pd.read_csv(args.test_data)
    y = df["label"].values
    feature_cols = [c for c in df.columns if c not in ("label", "device_id")]
    X = df[feature_cols].values.astype(np.float32)
    
    print(f"Features: {len(feature_cols)}")
    print(f"Test samples: {len(X)}")
    print(f"Benign: {(y == 0).sum()}, Attack: {(y == 1).sum()}\n")
    
    # Load FL model
    print("Loading FL model...")
    global model
    model = load_fl_model(args.fl_model, len(feature_cols))
    
    # Compute reconstruction errors for all samples
    print("Computing reconstruction errors...")
    X_tensor = torch.tensor(X, dtype=torch.float32)
    with torch.no_grad():
        recon = model(X_tensor)
        recon_errors = ((X_tensor - recon) ** 2).mean(dim=1).numpy()
    
    # Determine threshold (97th percentile of benign)
    benign_errors = recon_errors[y == 0]
    if len(benign_errors) > 0:
        threshold = np.percentile(benign_errors, 97.0)
    else:
        threshold = np.percentile(recon_errors, 97.0)
    
    predictions = (recon_errors > threshold).astype(int)
    
    print(f"Threshold: {threshold:.6f}")
    print(f"Predicted attacks: {(predictions == 1).sum()}")
    print(f"Actual attacks: {(y == 1).sum()}\n")
    
    # Select samples to explain
    # Get benign and attack samples
    benign_indices = np.where(y == 0)[0]
    attack_indices = np.where(y == 1)[0]
    
    n_benign = min(args.n_samples // 2, len(benign_indices))
    n_attack = min(args.n_samples // 2, len(attack_indices))
    
    # Sample evenly
    np.random.seed(42)
    selected_benign = np.random.choice(benign_indices, n_benign, replace=False) if n_benign > 0 else []
    selected_attack = np.random.choice(attack_indices, n_attack, replace=False)
    selected_indices = np.concatenate([selected_benign, selected_attack])
    
    X_explain = X[selected_indices]
    y_explain = y[selected_indices]
    
    print(f"Explaining {len(X_explain)} samples ({n_benign} benign, {n_attack} attacks)")
    
    # Background dataset for SHAP (sample from benign if available)
    if len(benign_indices) >= args.n_background:
        background_indices = np.random.choice(benign_indices, args.n_background, replace=False)
    else:
        background_indices = np.random.choice(len(X), args.n_background, replace=False)
    
    X_background = X[background_indices]
    
    # Create SHAP explainer
    print("\nComputing SHAP values (this may take a few minutes)...")
    explainer = shap.KernelExplainer(reconstruction_error_fn, X_background)
    shap_values_raw = explainer.shap_values(X_explain)
    
    # KernelExplainer returns a list for multi-output, take first element
    if isinstance(shap_values_raw, list):
        shap_values = shap_values_raw[0]
    else:
        shap_values = shap_values_raw
    
    print(f"SHAP values shape: {shap_values.shape}")
    
    # Save SHAP values
    shap_output = os.path.join(args.out_dir, f"shap_values_{args.device_name}.npz")
    np.savez_compressed(
        shap_output,
        shap_values=shap_values,
        X_explain=X_explain,
        y_explain=y_explain,
        feature_names=feature_cols
    )
    print(f"\nSaved SHAP values to: {shap_output}")
    
    # Compute feature importance (mean absolute SHAP values)
    feature_importance = np.abs(shap_values).mean(axis=0)
    importance_df = pd.DataFrame({
        'feature': feature_cols,
        'importance': feature_importance
    }).sort_values('importance', ascending=False)
    
    print(f"\n{'='*60}")
    print("Top 10 Most Important Features:")
    print(f"{'='*60}")
    for idx, row in importance_df.head(10).iterrows():
        print(f"{row['feature']:25s}: {row['importance']:.6f}")
    
    # Save feature importance
    importance_csv = os.path.join(args.out_dir, f"feature_importance_{args.device_name}.csv")
    importance_df.to_csv(importance_csv, index=False)
    print(f"\nSaved feature importance to: {importance_csv}")
    
    # Create visualizations
    print("\nGenerating visualizations...")
    
    # 1. Bar plot of feature importance
    plt.figure(figsize=(10, 8))
    top_features = importance_df.head(20)
    plt.barh(range(len(top_features)), top_features['importance'])
    plt.yticks(range(len(top_features)), top_features['feature'])
    plt.xlabel('Mean |SHAP value| (average impact on reconstruction error)')
    plt.title(f'Top 20 Feature Importance - {args.device_name}')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    bar_plot = os.path.join(args.out_dir, f"shap_importance_{args.device_name}.png")
    plt.savefig(bar_plot, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved bar plot: {bar_plot}")
    
    # 3. Save summary statistics
    summary_stats = {
        'device': args.device_name,
        'n_features': len(feature_cols),
        'n_samples_explained': len(X_explain),
        'n_benign': int(n_benign),
        'n_attack': int(n_attack),
        'threshold': float(threshold),
        'top_10_features': importance_df.head(10)[['feature', 'importance']].to_dict('records')
    }
    
    stats_json = os.path.join(args.out_dir, f"shap_summary_{args.device_name}.json")
    with open(stats_json, 'w') as f:
        json.dump(summary_stats, f, indent=2)
    print(f"  Saved summary stats: {stats_json}")
    
    print(f"\n{'='*60}")
    print("[OK] SHAP analysis complete!")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
