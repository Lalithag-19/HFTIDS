import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from evaluate_utils import plot_loss_curve, evaluate_predictions, plot_roc_curve
import os
import json

# --- Model ---
class Autoencoder(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 16), nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.Linear(16, 32), nn.ReLU(),
            nn.Linear(32, 64), nn.ReLU(),
            nn.Linear(64, input_dim)
        )
    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z)

def get_device_data(device_id):
    train_path = f"data/preprocessed/train/device_ECG-{device_id}.csv"
    test_path = f"data/preprocessed/test/device_ECG-{device_id}.csv"
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    feature_cols = [c for c in train_df.columns if c != "label" and pd.api.types.is_numeric_dtype(train_df[c])]
    X_train = train_df[feature_cols]
    y_train = train_df["label"]
    X_test = test_df[feature_cols]
    y_test = test_df["label"]
    # Use only benign samples for training
    benign_idx = (y_train == 0)
    X_train = X_train[benign_idx]
    scaler = MinMaxScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    return X_train, X_test, y_test, test_df

def train_local(model, X, epochs=3, batch_size=256, lr=0.001):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    X = torch.tensor(X, dtype=torch.float32)
    loader = torch.utils.data.DataLoader(X, batch_size=batch_size, shuffle=True)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    model.train()
    for _ in range(epochs):
        for batch in loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            recon = model(batch)
            loss = criterion(recon, batch)
            loss.backward()
            optimizer.step()
    return model

def get_model_weights(model):
    return [p.data.cpu().numpy().copy() for p in model.parameters()]

def set_model_weights(model, weights):
    for p, w in zip(model.parameters(), weights):
        p.data = torch.tensor(w, dtype=p.data.dtype, device=p.data.device)

def fedavg(weights_list):
    avg = []
    for weights in zip(*weights_list):
        avg.append(np.mean(weights, axis=0))
    return avg

def rebalance_test(test_df, benign_ratio=0.9, random_state=42):
    benign_idx = test_df['label'] == 0
    attack_idx = test_df['label'] == 1
    n_total = len(test_df)
    n_benign = int(benign_ratio * n_total)
    n_attack = n_total - n_benign
    benign_sample = test_df[benign_idx].sample(n=n_benign, random_state=random_state) if n_benign < benign_idx.sum() else test_df[benign_idx]
    attack_sample = test_df[attack_idx].sample(n=n_attack, random_state=random_state) if n_attack < attack_idx.sum() else test_df[attack_idx]
    test_df_bal = pd.concat([benign_sample, attack_sample]).sample(frac=1, random_state=random_state)
    return test_df_bal

def main():
    device_ids = [1,2,3,4]
    gateways = {'A': [1,2], 'B': [3,4]}
    num_rounds = 50
    threshold_percentiles = {1: 95, 2: 93, 3: 97, 4: 91}
    input_dim = None
    device_data = {}
    # Load all device data first
    for i in device_ids:
        X_train, X_test, y_test, test_df = get_device_data(i)
        device_data[i] = (X_train, X_test, y_test, test_df)
        if input_dim is None:
            input_dim = X_train.shape[1]

    # Initialize global model
    global_model = Autoencoder(input_dim)
    global_weights = get_model_weights(global_model)
    global_loss = []
    for rnd in range(1, num_rounds+1):
        # Device-level training
        device_weights = {}
        for i in device_ids:
            model = Autoencoder(input_dim)
            set_model_weights(model, global_weights)
            X_train, _, _, _ = device_data[i]
            model = train_local(model, X_train, epochs=3)
            device_weights[i] = get_model_weights(model)
        # Gateway aggregation
        gateway_weights = {}
        for gw, devs in gateways.items():
            gw_weights = [device_weights[i] for i in devs]
            gateway_weights[gw] = fedavg(gw_weights)
        # Server aggregation
        global_weights = fedavg([gateway_weights['A'], gateway_weights['B']])
        set_model_weights(global_model, global_weights)

        # Compute global loss on all device training data
        global_model.eval()
        all_train_X = []
        for i in device_ids:
            X_train, _, _, _ = device_data[i]
            all_train_X.append(X_train)
        X_train_all = np.vstack(all_train_X)
        X_tensor = torch.tensor(X_train_all, dtype=torch.float32)
        with torch.no_grad():
            recon = global_model(X_tensor)
            loss = torch.mean((recon - X_tensor) ** 2).item()
        global_loss.append(loss)
        plot_loss_curve(global_loss, out_path="outputs/metrics/hierarchical_fl_loss_convergence.png")
    # Evaluate final global model on each device's test set (rebalance to 90% benign, 10% attack)
    os.makedirs("outputs/metrics", exist_ok=True)
    for i in device_ids:
        _, _, _, test_df = device_data[i]
        test_df_bal = rebalance_test(test_df, benign_ratio=0.9)
        X_test_bal = test_df_bal.drop(columns=['label','device_id']).values
        y_test_bal = test_df_bal['label'].values
        global_model.eval()
        X = torch.tensor(X_test_bal, dtype=torch.float32)
        with torch.no_grad():
            recon = global_model(X)
            errors = torch.mean((recon - X) ** 2, dim=1).cpu().numpy()
        device_threshold = threshold_percentiles[i]
        threshold = np.percentile(errors[y_test_bal==0], device_threshold)
        metrics = evaluate_predictions(errors, y_test_bal, threshold)
        print(f"\nDevice ECG-{i} (global model, 90/10 test):")
        for k in ['roc_auc','pr_auc','f1','precision','recall','mcc']:
            print(f"{k}: {metrics[k]}")
        plot_roc_curve(y_test_bal, errors, out_path=f"outputs/metrics/hierarchical_fl_roc_device{i}_final.png")
        # Save metrics
        metrics_to_save = {k: metrics[k] for k in ['roc_auc','pr_auc','f1','precision','recall','mcc']}
        with open(f"outputs/metrics/hierarchical_fl_global_metrics_device{i}_final.json", "w") as f:
            json.dump(metrics_to_save, f, indent=2)

if __name__ == "__main__":
    main()
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import MinMaxScaler
import pandas as pd
from collections import defaultdict
from evaluate_utils import plot_loss_curve

# --- Model ---
class Autoencoder(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 16), nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.Linear(16, 32), nn.ReLU(),
            nn.Linear(32, 64), nn.ReLU(),
            nn.Linear(64, input_dim)
        )
    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z)

def get_device_data(device_id):
    train_path = f"data/preprocessed/train/device_ECG-{device_id}.csv"
    test_path = f"data/preprocessed/test/device_ECG-{device_id}.csv"
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    # Drop label and any non-numeric columns (e.g., device ID)
    feature_cols = [c for c in train_df.columns if c != "label" and pd.api.types.is_numeric_dtype(train_df[c])]
    X_train = train_df[feature_cols]
    y_train = train_df["label"]
    X_test = test_df[feature_cols]
    y_test = test_df["label"]
    # Use only benign samples for training (unsupervised)

    import numpy as np
    import torch
    import torch.nn as nn
    import torch.optim as optim
    import pandas as pd
    from sklearn.preprocessing import MinMaxScaler
    from evaluate_utils import plot_loss_curve, evaluate_predictions, plot_roc_curve
    import os
    import json

    # --- Model ---
    class Autoencoder(nn.Module):
        def __init__(self, input_dim):
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Linear(input_dim, 64), nn.ReLU(),
                nn.Linear(64, 32), nn.ReLU(),
                nn.Linear(32, 16), nn.ReLU()
            )
            self.decoder = nn.Sequential(
                nn.Linear(16, 32), nn.ReLU(),
                nn.Linear(32, 64), nn.ReLU(),
                nn.Linear(64, input_dim)
            )
        def forward(self, x):
            z = self.encoder(x)
            return self.decoder(z)

    def get_device_data(device_id):
        train_path = f"data/preprocessed/train/device_ECG-{device_id}.csv"
        test_path = f"data/preprocessed/test/device_ECG-{device_id}.csv"
        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)
        feature_cols = [c for c in train_df.columns if c != "label" and pd.api.types.is_numeric_dtype(train_df[c])]
        X_train = train_df[feature_cols]
        y_train = train_df["label"]
        X_test = test_df[feature_cols]
        y_test = test_df["label"]
        # Use only benign samples for training
        benign_idx = (y_train == 0)
        X_train = X_train[benign_idx]
        scaler = MinMaxScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
        return X_train, X_test, y_test, test_df

    def train_autoencoder(model, X, epochs=50, batch_size=256, lr=0.001):
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = model.to(device)
        X = torch.tensor(X, dtype=torch.float32)
        loader = torch.utils.data.DataLoader(X, batch_size=batch_size, shuffle=True)
        optimizer = optim.Adam(model.parameters(), lr=lr)
        criterion = nn.MSELoss()
        model.train()
        losses = []
        for _ in range(epochs):
            epoch_loss = 0
            for batch in loader:
                batch = batch.to(device)
                optimizer.zero_grad()
                recon = model(batch)
                loss = criterion(recon, batch)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * batch.size(0)
            losses.append(epoch_loss / len(X))
        return model, losses

    def rebalance_test(test_df, benign_ratio=0.9, random_state=42):
        benign_idx = test_df['label'] == 0
        attack_idx = test_df['label'] == 1
        n_total = len(test_df)
        n_benign = int(benign_ratio * n_total)
        n_attack = n_total - n_benign
        benign_sample = test_df[benign_idx].sample(n=n_benign, random_state=random_state) if n_benign < benign_idx.sum() else test_df[benign_idx]
        attack_sample = test_df[attack_idx].sample(n=n_attack, random_state=random_state) if n_attack < attack_idx.sum() else test_df[attack_idx]
        test_df_bal = pd.concat([benign_sample, attack_sample]).sample(frac=1, random_state=random_state)
        return test_df_bal

    def main():
        device_ids = [1,2,3,4]
        threshold_percentiles = {1: 95, 2: 93, 3: 97, 4: 91}
        # 1. Aggregate all benign train data
        X_train_all = []
        for i in device_ids:
            X_train, _, _, _ = get_device_data(i)
            X_train_all.append(X_train)
        X_train_all = np.vstack(X_train_all)
        # 2. Train global model
        model = Autoencoder(X_train_all.shape[1])
        model, losses = train_autoencoder(model, X_train_all, epochs=50)
        # 3. Plot loss convergence
        os.makedirs("outputs/metrics", exist_ok=True)
        plot_loss_curve(losses, out_path="outputs/metrics/hierarchical_fl_loss_convergence.png")
        # 4. Evaluate on each device's test set (rebalance to 90% benign, 10% attack)
        for i in device_ids:
            _, X_test, y_test, test_df = get_device_data(i)
            test_df_bal = rebalance_test(test_df, benign_ratio=0.9)
            X_test_bal = test_df_bal.drop(columns=['label','device_id']).values
            y_test_bal = test_df_bal['label'].values
            model.eval()
            X = torch.tensor(X_test_bal, dtype=torch.float32)
            with torch.no_grad():
                recon = model(X)
                errors = torch.mean((recon - X) ** 2, dim=1).cpu().numpy()
            device_threshold = threshold_percentiles[i]
            threshold = np.percentile(errors[y_test_bal==0], device_threshold)
            metrics = evaluate_predictions(errors, y_test_bal, threshold)
            print(f"\nDevice ECG-{i} (global model, 90/10 test):")
            for k in ['roc_auc','pr_auc','f1','precision','recall','mcc']:
                print(f"{k}: {metrics[k]}")
            plot_roc_curve(y_test_bal, errors, out_path=f"outputs/metrics/fl_roc_device{i}_final.png")
            # Save metrics
            metrics_to_save = {k: metrics[k] for k in ['roc_auc','pr_auc','f1','precision','recall','mcc']}
            with open(f"outputs/metrics/fl_global_metrics_device{i}_final.json", "w") as f:
                json.dump(metrics_to_save, f, indent=2)

    if __name__ == "__main__":
        main()
