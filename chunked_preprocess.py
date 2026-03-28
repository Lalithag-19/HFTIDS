#!/usr/bin/env python3
import os, glob, math, argparse
import pandas as pd
import numpy as np
from collections import defaultdict
from tqdm import tqdm

# default numeric features (keep your original ordering)
NUMERIC_FEATURES = [
 "Header_Length","Protocol Type","Time_To_Live","Rate","fin_flag_number",
 "syn_flag_number","rst_flag_number","psh_flag_number","ack_flag_number",
 "ece_flag_number","cwr_flag_number","ack_count","syn_count","fin_count",
 "rst_count","HTTP","HTTPS","DNS","Telnet","SMTP","SSH","IRC","TCP",
 "UDP","DHCP","ARP","ICMP","IGMP","IPv","LLC","Tot sum","Min","Max",
 "AVG","Std","Tot size","IAT","Number","Variance"
]
SKEWED_LOG = ("IAT","Rate","Tot sum","Tot size")

def find_csv_files(root):
    files = sorted(glob.glob(os.path.join(root, "**", "*.csv"), recursive=True))
    return [f for f in files if not f.lower().endswith("readme.csv")]

def sample_files(csv_files, sample_target=200_000, chunk_rows=100_000, seed=42):
    rng = np.random.RandomState(seed)
    sample_list = []
    for f in csv_files:
        for chunk in pd.read_csv(f, chunksize=chunk_rows):
            remaining = sample_target - sum([len(s) for s in sample_list])
            if remaining <= 0:
                break
            frac = min(1.0, remaining / len(chunk))
            if frac <= 0.01:
                sub = chunk.sample(frac=frac, random_state=rng)
            else:
                sub = chunk.sample(n=max(1,int(frac*len(chunk))), random_state=rng)
            sample_list.append(sub)
            if sum([len(s) for s in sample_list]) >= sample_target:
                break
        if sum([len(s) for s in sample_list]) >= sample_target:
            break
    if not sample_list:
        return pd.DataFrame()
    sample_df = pd.concat(sample_list, ignore_index=True)
    cols = [c for c in NUMERIC_FEATURES if c in sample_df.columns]
    return sample_df[cols].copy()

def estimate_clip_bounds(sample_df):
    bounds = {}
    for c in sample_df.columns:
        col = pd.to_numeric(sample_df[c], errors="coerce").dropna()
        if col.empty:
            bounds[c] = (0.0, 0.0); continue
        low = col.quantile(0.001); high = col.quantile(0.999)
        if not np.isfinite(low) or not np.isfinite(high) or high <= low:
            med = col.median()
            if med == 0:
                low, high = -1e-6, 1e-6
            else:
                low, high = med*0.999, med*1.001
        bounds[c] = (float(low), float(high))
    return bounds

def assign_device_by_protocol(row, rng):
    """
    Assign device based on protocol dominance for heterogeneous data distribution.
    
    ECG-1: MQTT-dominant (IoT telemetry)
    ECG-2: HTTP/HTTPS-dominant (web monitoring)
    ECG-3: Mixed protocols (gateway device)
    ECG-4: UDP/DNS-dominant (lightweight streaming)
    """
    # Extract protocol features (binary flags)
    mqtt = row.get('MQTT', 0)
    http = row.get('HTTP', 0)
    https = row.get('HTTPS', 0)
    udp = row.get('UDP', 0)
    dns = row.get('DNS', 0)
    tcp = row.get('TCP', 0)
    
    # Protocol-based assignment with some randomization (80% deterministic, 20% random)
    if rng.random() < 0.8:  # 80% protocol-based
        if mqtt > 0:
            return 'ECG-1'
        elif http > 0 or https > 0:
            return 'ECG-2'
        elif udp > 0 or dns > 0:
            return 'ECG-4'
        elif tcp > 0:
            return 'ECG-3'
        else:
            # Fallback for other protocols
            return rng.choice(['ECG-3'])  # Gateway handles misc
    else:  # 20% random to ensure all devices see diverse samples
        return rng.choice(['ECG-1', 'ECG-2', 'ECG-3', 'ECG-4'])


def process_and_write(csv_files, bounds, out_dir, chunk_rows=100_000, seed=42):
    os.makedirs(out_dir, exist_ok=True)
    device_names = ["ECG-1","ECG-2","ECG-3","ECG-4"]
    for dev in device_names:
        p = os.path.join(out_dir, f"device_{dev}.csv")
        if os.path.exists(p):
            os.remove(p)

    sample_min = {c: lo for c,(lo,hi) in bounds.items()}
    sample_max = {c: hi if hi>lo else lo+1e-6 for c,(lo,hi) in bounds.items()}

    rng = np.random.RandomState(seed)
    
    # Statistics tracking
    device_stats = {dev: {'total': 0, 'benign': 0, 'attack': 0} for dev in device_names}
    
    for f in tqdm(csv_files, desc=f"Processing {os.path.basename(out_dir)}"):
        for chunk in pd.read_csv(f, chunksize=chunk_rows):
            cols_keep = [c for c in NUMERIC_FEATURES if c in chunk.columns]
            if not cols_keep:
                continue
            sub = chunk[cols_keep].copy()
            
            # Check if there's a Label column in the data
            if 'Label' in chunk.columns or 'label' in chunk.columns:
                label_col = 'Label' if 'Label' in chunk.columns else 'label'
                # Convert label column to binary: Benign/Normal -> 0, anything else -> 1
                sub["label"] = chunk[label_col].apply(
                    lambda x: 0 if str(x).lower() in ['benign', 'normal'] else 1
                )
            else:
                # Fallback to filename-based labeling
                label = 0 if "benign" in os.path.basename(f).lower() or "normal" in os.path.basename(f).lower() else 1
                sub["label"] = label
            for c in cols_keep:
                sub[c] = pd.to_numeric(sub[c], errors="coerce")
                sub[c].replace([np.inf, -np.inf], np.nan, inplace=True)
                sub[c] = sub[c].fillna(0.0)
            for c in SKEWED_LOG:
                if c in sub.columns:
                    sub[c] = sub[c].apply(lambda x: x if x>=0 else abs(x))
                    sub[c] = np.log1p(sub[c].astype(float))
            for c in cols_keep:
                if c in bounds:
                    lo, hi = bounds[c]; sub[c] = sub[c].clip(lower=lo, upper=hi)
            for c in cols_keep:
                mi = sample_min.get(c, 0.0); ma = sample_max.get(c, mi+1e-6)
                if ma>mi:
                    sub[c] = (sub[c] - mi) / (ma - mi)
                else:
                    sub[c] = 0.0
            rows = []
            for lbl in sorted(sub["label"].unique()):
                part = sub[sub["label"]==lbl].copy().reset_index(drop=True)
                n = len(part)
                if n==0:
                    continue
                # Protocol-based assignment instead of round-robin
                for i in range(n):
                    dev = assign_device_by_protocol(part.iloc[i], rng)
                    part.at[i, "device_id"] = dev
                    # Update statistics
                    device_stats[dev]['total'] += 1
                    if lbl == 0:
                        device_stats[dev]['benign'] += 1
                    else:
                        device_stats[dev]['attack'] += 1
                rows.append(part)
            if not rows:
                continue
            out_chunk = pd.concat(rows, ignore_index=True)
            for dev in device_names:
                subdev = out_chunk[out_chunk["device_id"]==dev]
                if subdev.empty: continue
                outp = os.path.join(out_dir, f"device_{dev}.csv")
                header = not os.path.exists(outp)
                subdev.to_csv(outp, mode="a", index=False, header=header)
    
    # Print distribution statistics
    print("\n===== PROTOCOL-BASED DEVICE ASSIGNMENT STATISTICS =====")
    print(f"{'Device':<10} {'Total':<10} {'Benign':<10} {'Attack':<10} {'Attack %':<10}")
    print("-" * 55)
    for dev in device_names:
        stats = device_stats[dev]
        attack_pct = (stats['attack'] / stats['total'] * 100) if stats['total'] > 0 else 0
        print(f"{dev:<10} {stats['total']:<10} {stats['benign']:<10} {stats['attack']:<10} {attack_pct:<10.2f}")
    print("=" * 55)
    print("Streaming processing complete. Device files in:", out_dir)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True, help="Path to train/ or test/ folder of CICIoMT2024")
    p.add_argument("--out-dir", required=True, help="Where to write preprocessed device CSVs")
    p.add_argument("--sample-rows", type=int, default=200_000)
    p.add_argument("--chunk-rows", type=int, default=100_000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    csv_files = find_csv_files(args.data_root)
    if not csv_files:
        raise RuntimeError("No CSV files found in DATA_ROOT: " + args.data_root)
    print("Found", len(csv_files), "CSV files in", args.data_root)
    print("Sampling to estimate bounds...")
    sample_df = sample_files(csv_files, sample_target=args.sample_rows, chunk_rows=args.chunk_rows, seed=args.seed)
    if sample_df.empty:
        raise RuntimeError("Sampling failed or returned empty. Check CSV content.")
    sample_df = sample_df[[c for c in NUMERIC_FEATURES if c in sample_df.columns]]
    bounds = estimate_clip_bounds(sample_df)
    import json
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "estimated_bounds.json"), "w") as fh:
        json.dump(bounds, fh, indent=2)
    print("Estimated bounds saved.")
    process_and_write(csv_files, bounds, args.out_dir, chunk_rows=args.chunk_rows, seed=args.seed)
    with open(os.path.join(args.out_dir, "numeric_features.txt"), "w") as fh:
        for c in [c for c in NUMERIC_FEATURES if c in sample_df.columns]:
            fh.write(c + "\n")
    print("Done.")

if __name__ == "__main__":
    main()
