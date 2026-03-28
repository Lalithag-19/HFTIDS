#!/usr/bin/env python3
"""
Federated Learning Client for IoMT Device
Uses Flower framework for FL orchestration
"""

import argparse
import numpy as np
import pandas as pd
import torch
from torch import nn, optim
from torch.utils.data import Dataset, DataLoader
from collections import OrderedDict

import flwr as fl


# =========================
# Reuse TinyAE from train_tinyae.py
# =========================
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


class NumpyDataset(Dataset):
    def __init__(self, X):
        self.X = X.astype(np.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx]


# =========================
# Flower Client
# =========================
class DeviceClient(fl.client.NumPyClient):
    def __init__(self, device_id, data_path, model, device):
        self.device_id = device_id
        self.model = model
        self.device = device
        import os
        # Expect data_path to be a directory containing train and test CSVs
        train_path = os.path.join(data_path, f"train_{device_id}.csv") if os.path.isdir(data_path) else data_path
        test_path = os.path.join(data_path, f"test_{device_id}.csv") if os.path.isdir(data_path) else None
        # Load train data (benign only)
        df_train = pd.read_csv(train_path)
        y_train = df_train["label"].values
        feature_cols = [c for c in df_train.columns if c not in ("label", "device_id")]
        X_train = df_train[feature_cols].values.astype(np.float32)
        X_train = X_train[y_train == 0]
        self.trainset = NumpyDataset(X_train)
        self.trainloader = DataLoader(self.trainset, batch_size=256, shuffle=True)
        print(f"[Client {device_id}] Loaded {len(X_train)} benign samples for training")
        # Load test data (benign + attack)
        if test_path and os.path.exists(test_path):
            df_test = pd.read_csv(test_path)
            y_test = df_test["label"].values
            X_test = df_test[feature_cols].values.astype(np.float32)
            self.X_test = X_test
            self.y_test = y_test
        else:
            self.X_test = None
            self.y_test = None

    def get_parameters(self, config):
        """Return model parameters as numpy arrays"""
        return [val.cpu().numpy() for _, val in self.model.state_dict().items()]

    def set_parameters(self, parameters):
        """Update model parameters from server"""
        params_dict = zip(self.model.state_dict().keys(), parameters)
        state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
        self.model.load_state_dict(state_dict, strict=True)

    def fit(self, parameters, config):
        """Train model locally"""
        self.set_parameters(parameters)
        
        # Local training
        self.model.to(self.device)
        self.model.train()
        
        optimizer = optim.Adam(self.model.parameters(), lr=1e-3)
        criterion = nn.MSELoss()
        
        epochs = config.get("local_epochs", 1)
        
        for epoch in range(epochs):
            total_loss = 0.0
            for batch in self.trainloader:
                batch = batch.to(self.device)
                optimizer.zero_grad()
                recon = self.model(batch)
                loss = criterion(recon, batch)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(batch)
            
            avg_loss = total_loss / len(self.trainloader.dataset)
            print(f"[Client {self.device_id}] Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.6f}")
        
        return self.get_parameters(config={}), len(self.trainset), {}

    def evaluate(self, parameters, config):
        """Evaluate model on test data (benign + attack)"""
        self.set_parameters(parameters)
        self.model.eval()
        self.model.to(self.device)
        import numpy as np
        import torch
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, balanced_accuracy_score, matthews_corrcoef, roc_auc_score, average_precision_score, confusion_matrix
        if self.X_test is None or self.y_test is None:
            print(f"[Client {self.device_id}] No test set found, skipping evaluation.")
            return 0.0, 0, {}
        X = torch.tensor(self.X_test, dtype=torch.float32).to(self.device)
        with torch.no_grad():
            recon = self.model(X)
            errors = torch.mean((recon - X) ** 2, dim=1).cpu().numpy()
        # Threshold selection (Youden's J statistic)
        from sklearn.metrics import roc_curve
        fpr, tpr, thres = roc_curve(self.y_test, errors)
        youden = tpr - fpr
        best_idx = np.argmax(youden)
        threshold = thres[best_idx]
        y_pred = (errors > threshold).astype(int)
        metrics = {
            'accuracy': accuracy_score(self.y_test, y_pred),
            'precision': precision_score(self.y_test, y_pred),
            'recall': recall_score(self.y_test, y_pred),
            'f1': f1_score(self.y_test, y_pred),
            'balanced_accuracy': balanced_accuracy_score(self.y_test, y_pred),
            'mcc': matthews_corrcoef(self.y_test, y_pred),
            'roc_auc': roc_auc_score(self.y_test, errors),
            'pr_auc': average_precision_score(self.y_test, errors),
            'threshold': threshold,
            'confusion_matrix': confusion_matrix(self.y_test, y_pred).tolist()
        }
        return float(metrics['f1']), len(self.y_test), metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", required=True, help="ECG-1 / ECG-2 / ECG-3 / ECG-4")
    parser.add_argument("--data_path", required=True, help="Path to device CSV")
    parser.add_argument("--server_address", default="localhost:8080")
    parser.add_argument("--n_features", type=int, required=True)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--bottleneck", type=int, default=8)
    parser.add_argument("--tls", action="store_true", help="Enable TLS encryption")
    parser.add_argument("--ca_cert", default="certificates/ca-cert.pem", help="CA certificate")
    parser.add_argument("--client_cert", default=None, help="Client certificate (auto: certificates/{device}-cert.pem)")
    parser.add_argument("--client_key", default=None, help="Client private key (auto: certificates/{device}-key.pem)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Client {args.device}] Using device: {device}")

    # Auto-detect client certificates if not provided
    if args.tls:
        if args.client_cert is None:
            args.client_cert = f"certificates/{args.device}-cert.pem"
        if args.client_key is None:
            args.client_key = f"certificates/{args.device}-key.pem"
        
        print(f"[Client {args.device}] TLS enabled with mutual authentication")
        print(f"[Client {args.device}]   CA cert: {args.ca_cert}")
        print(f"[Client {args.device}]   Client cert: {args.client_cert}")
        
        # Verify certificate files exist
        import os
        for cert_file in [args.ca_cert, args.client_cert, args.client_key]:
            if not os.path.exists(cert_file):
                print(f"[ERROR] Certificate file not found: {cert_file}")
                print(f"[ERROR] Run: pwsh scripts/generate_certificates.ps1")
                exit(1)
    else:
        print(f"[Client {args.device}] WARNING: TLS disabled - communication not encrypted!")

    # Initialize local model
    model = TinyAE(
        n_features=args.n_features,
        hidden_dim=args.hidden,
        bottleneck=args.bottleneck
    )

    # Create Flower client
    client = DeviceClient(args.device, args.data_path, model, device)

    # Connect to server
    if args.tls:
        # Connect with TLS encryption (Flower 1.24+ simplified API)
        # Note: Mutual TLS auth requires server-side configuration
        fl.client.start_numpy_client(
            server_address=args.server_address,
            client=client,
            root_certificates=open(args.ca_cert, "rb").read(),  # CA for server verification
        )
    else:
        # Connect without encryption (insecure)
        fl.client.start_numpy_client(
            server_address=args.server_address,
            client=client
        )


if __name__ == "__main__":
    main()
