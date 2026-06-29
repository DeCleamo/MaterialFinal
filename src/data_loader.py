"""
Data Loader Module
==================
Downloads and preprocesses the UCI Superconductivity Dataset (ID: 464).
21,263 superconductors with 81 pre-computed features + critical temperature (Tc).

Reference: Hamidieh, K. (2018). "A data-driven statistical model for predicting
the critical temperature of a superconductor." Computational Materials Science.
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from ucimlrepo import fetch_ucirepo
import joblib


def download_dataset(cache_dir="data"):
    """
    Download UCI Superconductivity dataset and cache locally.
    
    Returns:
        tuple: (features_df, targets_df, feature_names)
    """
    os.makedirs(cache_dir, exist_ok=True)
    cache_features = os.path.join(cache_dir, "features.pkl")
    cache_targets = os.path.join(cache_dir, "targets.pkl")
    
    if os.path.exists(cache_features) and os.path.exists(cache_targets):
        print("[INFO] Loading cached dataset...")
        X = joblib.load(cache_features)
        y = joblib.load(cache_targets)
    else:
        print("[INFO] Downloading UCI Superconductivity Dataset (ID: 464)...")
        print("[INFO] 21,263 superconductors × 81 features + Tc target")
        dataset = fetch_ucirepo(id=464)
        X = dataset.data.features
        y = dataset.data.targets
        
        # Cache for future runs
        joblib.dump(X, cache_features)
        joblib.dump(y, cache_targets)
        print(f"[INFO] Dataset cached to {cache_dir}/")
    
    feature_names = list(X.columns)
    print(f"[INFO] Dataset shape: {X.shape[0]} samples × {X.shape[1]} features")
    print(f"[INFO] Target: critical_temp (Tc) — range [{y.values.min():.2f}, {y.values.max():.2f}] K")
    
    return X, y, feature_names


def clean_dataset(X, y):
    """
    Clean and validate the dataset.
    
    - Remove rows with NaN values
    - Remove duplicate rows
    - Remove zero-variance features
    - Log transformations for skewed features
    
    Returns:
        tuple: (cleaned_X, cleaned_y, removed_info)
    """
    initial_shape = X.shape
    removed_info = {}
    
    # 1. Handle NaN
    nan_mask = X.isna().any(axis=1) | y.isna().any(axis=1)
    nan_count = nan_mask.sum()
    if nan_count > 0:
        X = X[~nan_mask].reset_index(drop=True)
        y = y[~nan_mask].reset_index(drop=True)
        removed_info["nan_rows"] = int(nan_count)
        print(f"[CLEAN] Removed {nan_count} rows with NaN values")
    
    # 2. Handle duplicates
    combined = pd.concat([X, y], axis=1)
    dup_mask = combined.duplicated()
    dup_count = dup_mask.sum()
    if dup_count > 0:
        X = X[~dup_mask].reset_index(drop=True)
        y = y[~dup_mask].reset_index(drop=True)
        removed_info["duplicate_rows"] = int(dup_count)
        print(f"[CLEAN] Removed {dup_count} duplicate rows")
    
    # 3. Remove zero-variance features
    zero_var_cols = X.columns[X.var() == 0].tolist()
    if zero_var_cols:
        X = X.drop(columns=zero_var_cols)
        removed_info["zero_var_features"] = zero_var_cols
        print(f"[CLEAN] Removed {len(zero_var_cols)} zero-variance features: {zero_var_cols}")
    
    # 4. Handle infinite values
    inf_mask = np.isinf(X.values).any(axis=1)
    inf_count = inf_mask.sum()
    if inf_count > 0:
        X = X[~inf_mask].reset_index(drop=True)
        y = y[~inf_mask].reset_index(drop=True)
        removed_info["inf_rows"] = int(inf_count)
        print(f"[CLEAN] Removed {inf_count} rows with infinite values")
    
    print(f"[CLEAN] Final shape: {X.shape[0]} samples × {X.shape[1]} features "
          f"(removed {initial_shape[0] - X.shape[0]} rows, "
          f"{initial_shape[1] - X.shape[1]} features)")
    
    removed_info["final_shape"] = X.shape
    return X, y, removed_info


def create_splits(X, y, test_size=0.15, val_size=0.15, random_state=42):
    """
    Create stratified train/validation/test splits.
    
    Stratification is done by binning Tc into 10 quantile groups to ensure
    each split has similar distribution of critical temperatures.
    
    Returns:
        dict: {"train": (X, y), "val": (X, y), "test": (X, y)}
    """
    # Create Tc bins for stratification
    y_flat = y.values.ravel()
    tc_bins = pd.qcut(y_flat, q=10, labels=False, duplicates="drop")
    
    # First split: train+val vs test
    X_temp, X_test, y_temp, y_test, bins_temp, _ = train_test_split(
        X, y, tc_bins,
        test_size=test_size,
        random_state=random_state,
        stratify=tc_bins
    )
    
    # Second split: train vs val
    val_fraction = val_size / (1 - test_size)
    tc_bins_temp = pd.qcut(y_temp.values.ravel(), q=10, labels=False, duplicates="drop")
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=val_fraction,
        random_state=random_state,
        stratify=tc_bins_temp
    )
    
    splits = {
        "train": (X_train.reset_index(drop=True), y_train.reset_index(drop=True)),
        "val": (X_val.reset_index(drop=True), y_val.reset_index(drop=True)),
        "test": (X_test.reset_index(drop=True), y_test.reset_index(drop=True)),
    }
    
    print(f"\n[SPLIT] Dataset splits (stratified by Tc quantiles):")
    for name, (sx, sy) in splits.items():
        print(f"  {name:5s}: {sx.shape[0]:6d} samples | "
              f"Tc range [{sy.values.min():.1f}, {sy.values.max():.1f}] K | "
              f"Mean Tc = {sy.values.mean():.1f} K")
    
    return splits


def load_and_prepare(cache_dir="data"):
    """
    Full data loading pipeline: download → clean → split.
    
    Returns:
        tuple: (splits_dict, feature_names, dataset_info)
    """
    print("=" * 70)
    print("  TRANSMON QUBIT MATERIALS SCREENING — DATA LOADING")
    print("=" * 70)
    
    X, y, feature_names = download_dataset(cache_dir)
    X, y, removed_info = clean_dataset(X, y)
    splits = create_splits(X, y)
    
    dataset_info = {
        "total_samples": X.shape[0],
        "n_features": X.shape[1],
        "feature_names": list(X.columns),
        "tc_range": (float(y.values.min()), float(y.values.max())),
        "tc_mean": float(y.values.mean()),
        "cleaning_info": removed_info,
    }
    
    print(f"\n[DONE] Data ready. {dataset_info['total_samples']} materials loaded.")
    print("=" * 70)
    
    return splits, list(X.columns), dataset_info


if __name__ == "__main__":
    splits, features, info = load_and_prepare()
    print(f"\nFeature columns ({len(features)}):")
    for i, f in enumerate(features):
        print(f"  {i+1:3d}. {f}")
