import os
import pandas as pd
import numpy as np
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import MinMaxScaler
from collections import Counter


def load_and_prepare_device_data(train_path, test_path, random_state=42):
    """
    Loads, rebalances (SMOTE), and normalizes data for a single device.
    Returns: X_train, y_train, X_test, y_test, scaler
    """
    # Load data
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    # Use only benign samples for training
    benign_train = train_df[train_df["label"] == 0]
    X_train = benign_train.drop(columns=["label"])
    y_train = benign_train["label"]
    X_test = test_df.drop(columns=["label"])
    y_test = test_df["label"]

    print(f"\nDevice: {os.path.basename(train_path)}")
    print("Benign samples for training:", len(y_train))
    print("Test set class distribution:", Counter(y_test))

    # Normalize features (fit only on benign train, apply to both)
    scaler = MinMaxScaler()
    X_train_norm = scaler.fit_transform(X_train)
    X_test_norm = scaler.transform(X_test)

    return X_train_norm, y_train.values, X_test_norm, y_test.values, scaler


def main():
    # Example usage for all 4 devices
    base_train = "data/preprocessed/train/device_ECG-{}.csv"
    base_test = "data/preprocessed/test/device_ECG-{}.csv"
    for dev in ["1", "2", "3", "4"]:
        train_path = base_train.format(dev)
        test_path = base_test.format(dev)
        X_train, y_train, X_test, y_test, scaler = load_and_prepare_device_data(train_path, test_path)
        # Save or use these arrays as needed for FL/centralized training

if __name__ == "__main__":
    main()
