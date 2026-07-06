"""
Training Pipeline
=================
Cross-validated training for all three models with metrics logging.
"""

import os
import time
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib

from src.models import get_model, MODEL_REGISTRY


def train_single_model(model_name, X_train, y_train, X_val, y_val, n_features):
    """Train a single model and return metrics."""
    print(f"\n{'─' * 50}")
    print(f"  Training: {model_name}")
    print(f"  {MODEL_REGISTRY[model_name]['description']}")
    print(f"{'─' * 50}")
    
    model = get_model(model_name, n_features)
    y_train_flat = y_train.values.ravel() if hasattr(y_train, "values") else y_train.ravel()
    y_val_flat = y_val.values.ravel() if hasattr(y_val, "values") else y_val.ravel()
    
    start = time.time()
    
    if model_name == "NeuralNetwork":
        model.fit(X_train, y_train, X_val=X_val, y_val=y_val)
    elif model_name == "XGBoost":
        model.fit(
            X_train, y_train_flat,
            eval_set=[(X_val, y_val_flat)],
            verbose=False,
        )
    else:
        model.fit(X_train, y_train_flat)
    
    train_time = time.time() - start
    
    # Predictions
    pred_train = model.predict(X_train)
    pred_val = model.predict(X_val)
    
    metrics = {
        "model": model_name,
        "train_r2": r2_score(y_train_flat, pred_train),
        "val_r2": r2_score(y_val_flat, pred_val),
        "train_mae": mean_absolute_error(y_train_flat, pred_train),
        "val_mae": mean_absolute_error(y_val_flat, pred_val),
        "train_rmse": np.sqrt(mean_squared_error(y_train_flat, pred_train)),
        "val_rmse": np.sqrt(mean_squared_error(y_val_flat, pred_val)),
        "train_time_sec": train_time,
    }
    
    print(f"  Train R²:  {metrics['train_r2']:.4f}  |  Val R²:  {metrics['val_r2']:.4f}")
    print(f"  Train MAE: {metrics['train_mae']:.2f} K  |  Val MAE: {metrics['val_mae']:.2f} K")
    print(f"  Train RMSE:{metrics['train_rmse']:.2f} K  |  Val RMSE:{metrics['val_rmse']:.2f} K")
    print(f"  Training time: {train_time:.1f}s")
    
    return model, metrics


def cross_validate_model(model_name, X, y, n_splits=5, n_features=None):
    """Run k-fold cross-validation for a model."""
    print(f"\n{'═' * 50}")
    print(f"  {n_splits}-FOLD CROSS-VALIDATION: {model_name}")
    print(f"{'═' * 50}")
    
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    y_flat = y.values.ravel() if hasattr(y, "values") else y.ravel()
    
    fold_metrics = []
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
        print(f"\n  Fold {fold+1}/{n_splits}")
        
        if hasattr(X, "iloc"):
            X_tr, X_va = X.iloc[train_idx], X.iloc[val_idx]
            y_tr = pd.DataFrame(y_flat[train_idx], columns=["critical_temp"])
            y_va = pd.DataFrame(y_flat[val_idx], columns=["critical_temp"])
        else:
            X_tr, X_va = X[train_idx], X[val_idx]
            y_tr, y_va = y_flat[train_idx], y_flat[val_idx]
        
        model = get_model(model_name, n_features or X.shape[1])
        
        if model_name == "NeuralNetwork":
            model.fit(X_tr, y_tr, X_val=X_va, y_val=y_va)
        elif model_name == "XGBoost":
            model.fit(X_tr, y_flat[train_idx],
                      eval_set=[(X_va, y_flat[val_idx])], verbose=False)
        else:
            model.fit(X_tr, y_flat[train_idx])
        
        pred = model.predict(X_va)
        
        fold_metrics.append({
            "fold": fold + 1,
            "r2": r2_score(y_flat[val_idx], pred),
            "mae": mean_absolute_error(y_flat[val_idx], pred),
            "rmse": np.sqrt(mean_squared_error(y_flat[val_idx], pred)),
        })
        print(f"    R²={fold_metrics[-1]['r2']:.4f}  MAE={fold_metrics[-1]['mae']:.2f}  "
              f"RMSE={fold_metrics[-1]['rmse']:.2f}")
    
    cv_summary = {
        "model": model_name,
        "r2_mean": np.mean([m["r2"] for m in fold_metrics]),
        "r2_std": np.std([m["r2"] for m in fold_metrics]),
        "mae_mean": np.mean([m["mae"] for m in fold_metrics]),
        "mae_std": np.std([m["mae"] for m in fold_metrics]),
        "rmse_mean": np.mean([m["rmse"] for m in fold_metrics]),
        "rmse_std": np.std([m["rmse"] for m in fold_metrics]),
        "fold_details": fold_metrics,
    }
    
    print(f"\n  CV Summary: R² = {cv_summary['r2_mean']:.4f} ± {cv_summary['r2_std']:.4f}")
    print(f"              MAE = {cv_summary['mae_mean']:.2f} ± {cv_summary['mae_std']:.2f} K")
    print(f"              RMSE = {cv_summary['rmse_mean']:.2f} ± {cv_summary['rmse_std']:.2f} K")
    
    return cv_summary


def train_all_models(splits, feature_info, output_dir="results", run_cv=True):
    """
    Train all three models, optionally with cross-validation.
    
    Returns:
        dict: {model_name: {"model": trained_model, "metrics": metrics_dict, "cv": cv_results}}
    """
    print("\n" + "=" * 70)
    print("  MODEL TRAINING PIPELINE")
    print("=" * 70)
    
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, "models"), exist_ok=True)
    
    X_train, y_train = splits["train"]
    X_val, y_val = splits["val"]
    n_features = X_train.shape[1]
    
    results = {}
    model_names = ["RandomForest", "XGBoost", "NeuralNetwork"]
    
    for name in model_names:
        # Train on train/val split
        model, metrics = train_single_model(name, X_train, y_train, X_val, y_val, n_features)
        
        # Cross-validation
        cv_results = None
        if run_cv:
            X_full = pd.concat([X_train, X_val], axis=0).reset_index(drop=True)
            y_full = pd.concat([y_train, y_val], axis=0).reset_index(drop=True)
            cv_results = cross_validate_model(name, X_full, y_full, n_splits=5, n_features=n_features)
        
        # Save model
        model_path = os.path.join(output_dir, "models", f"{name}.pkl")
        if name == "NeuralNetwork":
            import torch
            torch.save(model.model.state_dict(), model_path.replace(".pkl", ".pt"))
            joblib.dump({"input_dim": n_features, "epochs": model.epochs}, model_path)
        else:
            joblib.dump(model, model_path)
        print(f"  [SAVED] {name} → {model_path}")
        
        results[name] = {
            "model": model,
            "metrics": metrics,
            "cv": cv_results,
        }
    
    # Save comparison summary
    summary = {name: {
        "val_r2": r["metrics"]["val_r2"],
        "val_mae": r["metrics"]["val_mae"],
        "val_rmse": r["metrics"]["val_rmse"],
        "train_time": r["metrics"]["train_time_sec"],
        "cv_r2_mean": r["cv"]["r2_mean"] if r["cv"] else None,
        "cv_r2_std": r["cv"]["r2_std"] if r["cv"] else None,
    } for name, r in results.items()}
    
    summary_path = os.path.join(output_dir, "training_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    
    print(f"\n[DONE] All models trained. Summary saved to {summary_path}")
    print("=" * 70)
    
    return results
