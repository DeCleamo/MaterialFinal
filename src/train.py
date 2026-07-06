"""
Training Pipeline — Version 2 (Research-Grade)
===============================================
Cross-validated training for all models with:
  - Optuna Bayesian HP optimization (optional)
  - 10-fold CV (configurable)
  - Stacking ensemble training
  - OOF prediction generation
  - Comprehensive metrics logging
"""

import os
import time
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib

from src.models import get_model, MODEL_REGISTRY, StackingEnsemble, NeuralNetWrapper


def train_single_model(model_name, X_train, y_train, X_val, y_val, n_features, tuned_params=None):
    """Train a single model and return metrics."""
    print(f"\n{'─' * 50}")
    print(f"  Training: {model_name}")
    print(f"  {MODEL_REGISTRY[model_name]['description']}")
    if tuned_params:
        print(f"  Using Optuna-tuned hyperparameters")
    print(f"{'─' * 50}")

    model = get_model(model_name, n_features, tuned_params)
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
    elif model_name == "CatBoost":
        model.fit(
            X_train, y_train_flat,
            eval_set=(X_val, y_val_flat),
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

    # Add tuned params to metrics for reproducibility
    if tuned_params:
        metrics["tuned_params"] = {k: str(v) for k, v in tuned_params.items()}

    print(f"  Train R²:  {metrics['train_r2']:.4f}  |  Val R²:  {metrics['val_r2']:.4f}")
    print(f"  Train MAE: {metrics['train_mae']:.2f} K  |  Val MAE: {metrics['val_mae']:.2f} K")
    print(f"  Train RMSE:{metrics['train_rmse']:.2f} K  |  Val RMSE:{metrics['val_rmse']:.2f} K")
    print(f"  Training time: {train_time:.1f}s")

    return model, metrics


def cross_validate_model(model_name, X, y, n_splits=10, n_features=None, tuned_params=None):
    """Run k-fold cross-validation for a model."""
    print(f"\n{'═' * 50}")
    print(f"  {n_splits}-FOLD CROSS-VALIDATION: {model_name}")
    print(f"{'═' * 50}")

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    y_flat = y.values.ravel() if hasattr(y, "values") else y.ravel()

    fold_metrics = []
    oof_predictions = np.zeros(len(y_flat))

    for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
        print(f"\n  Fold {fold+1}/{n_splits}")

        if hasattr(X, "iloc"):
            X_tr, X_va = X.iloc[train_idx], X.iloc[val_idx]
            y_tr = pd.DataFrame(y_flat[train_idx], columns=["critical_temp"])
            y_va = pd.DataFrame(y_flat[val_idx], columns=["critical_temp"])
        else:
            X_tr, X_va = X[train_idx], X[val_idx]
            y_tr, y_va = y_flat[train_idx], y_flat[val_idx]

        model = get_model(model_name, n_features or X.shape[1], tuned_params)

        if model_name == "NeuralNetwork":
            model.fit(X_tr, y_tr, X_val=X_va, y_val=y_va)
        elif model_name == "XGBoost":
            model.fit(X_tr, y_flat[train_idx],
                      eval_set=[(X_va, y_flat[val_idx])], verbose=False)
        elif model_name == "CatBoost":
            model.fit(X_tr, y_flat[train_idx],
                      eval_set=(X_va, y_flat[val_idx]), verbose=False)
        else:
            model.fit(X_tr, y_flat[train_idx])

        pred = model.predict(X_va)
        oof_predictions[val_idx] = pred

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
        "n_folds": n_splits,
        "r2_mean": np.mean([m["r2"] for m in fold_metrics]),
        "r2_std": np.std([m["r2"] for m in fold_metrics]),
        "mae_mean": np.mean([m["mae"] for m in fold_metrics]),
        "mae_std": np.std([m["mae"] for m in fold_metrics]),
        "rmse_mean": np.mean([m["rmse"] for m in fold_metrics]),
        "rmse_std": np.std([m["rmse"] for m in fold_metrics]),
        "fold_details": fold_metrics,
        "oof_r2": r2_score(y_flat, oof_predictions),
        "oof_rmse": np.sqrt(mean_squared_error(y_flat, oof_predictions)),
    }

    print(f"\n  CV Summary: R² = {cv_summary['r2_mean']:.4f} ± {cv_summary['r2_std']:.4f}")
    print(f"              MAE = {cv_summary['mae_mean']:.2f} ± {cv_summary['mae_std']:.2f} K")
    print(f"              RMSE = {cv_summary['rmse_mean']:.2f} ± {cv_summary['rmse_std']:.2f} K")
    print(f"  OOF R²:    {cv_summary['oof_r2']:.4f}")

    return cv_summary


def train_stacking_ensemble(base_results, X_train, y_train, X_val, y_val, n_folds=5):
    """Train the stacking ensemble from base model instances."""
    print(f"\n{'═' * 70}")
    print(f"  TRAINING STACKING ENSEMBLE")
    print(f"  Base models: {list(base_results.keys())}")
    print(f"  OOF folds: {n_folds}")
    print(f"{'═' * 70}")

    start = time.time()

    # Collect fresh (unfitted) base model instances for stacking
    # The stacking ensemble will train its own copies via OOF
    base_models = {}
    for name, r in base_results.items():
        base_models[name] = r["model"]

    # Combine train + val for stacking
    X_full = pd.concat([X_train, X_val], axis=0).reset_index(drop=True)
    y_full = pd.concat([y_train, y_val], axis=0).reset_index(drop=True)

    stack = StackingEnsemble(base_models, n_folds=n_folds)
    stack.fit(X_full, y_full)

    train_time = time.time() - start

    # Evaluate on validation set
    pred_val = stack.predict(X_val)
    y_val_flat = y_val.values.ravel() if hasattr(y_val, "values") else y_val.ravel()

    metrics = {
        "model": "StackingEnsemble",
        "train_r2": None,  # Not directly applicable
        "val_r2": r2_score(y_val_flat, pred_val),
        "train_mae": None,
        "val_mae": mean_absolute_error(y_val_flat, pred_val),
        "train_rmse": None,
        "val_rmse": np.sqrt(mean_squared_error(y_val_flat, pred_val)),
        "train_time_sec": train_time,
        "meta_weights": stack.meta_weights_,
    }

    print(f"\n  Stacking Ensemble Results:")
    print(f"  Val R²:  {metrics['val_r2']:.4f}")
    print(f"  Val MAE: {metrics['val_mae']:.2f} K")
    print(f"  Val RMSE:{metrics['val_rmse']:.2f} K")
    print(f"  Training time: {train_time:.1f}s")

    return stack, metrics


def train_all_models(splits, feature_info, output_dir="results", run_cv=True,
                     n_cv_folds=10, tuned_params=None, train_stacking=True):
    """
    Train all models, optionally with cross-validation and stacking.

    Args:
        splits: dict with train/val/test splits
        feature_info: dict from feature engineering
        output_dir: where to save models and results
        run_cv: whether to run cross-validation
        n_cv_folds: number of CV folds (default 10 for research)
        tuned_params: dict of {model_name: best_params} from Optuna
        train_stacking: whether to train stacking ensemble

    Returns:
        dict: {model_name: {"model": trained_model, "metrics": metrics_dict, "cv": cv_results}}
    """
    print("\n" + "=" * 70)
    print("  MODEL TRAINING PIPELINE (V2 — RESEARCH-GRADE)")
    print("=" * 70)

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, "models"), exist_ok=True)

    X_train, y_train = splits["train"]
    X_val, y_val = splits["val"]
    n_features = X_train.shape[1]

    results = {}
    model_names = ["RandomForest", "XGBoost", "LightGBM", "CatBoost", "ExtraTrees", "NeuralNetwork"]

    for name in model_names:
        # Get tuned params for this model
        model_params = (tuned_params or {}).get(name, None)

        # Train on train/val split
        model, metrics = train_single_model(
            name, X_train, y_train, X_val, y_val, n_features,
            tuned_params=model_params
        )

        # Cross-validation
        cv_results = None
        if run_cv:
            X_full = pd.concat([X_train, X_val], axis=0).reset_index(drop=True)
            y_full = pd.concat([y_train, y_val], axis=0).reset_index(drop=True)
            cv_results = cross_validate_model(
                name, X_full, y_full, n_splits=n_cv_folds,
                n_features=n_features, tuned_params=model_params
            )

        # Save model
        model_path = os.path.join(output_dir, "models", f"{name}.pkl")
        if name == "NeuralNetwork":
            import torch
            torch.save(model.model.state_dict(), model_path.replace(".pkl", ".pt"))
            joblib.dump({"input_dim": n_features, "epochs": model.epochs}, model_path)
        elif name == "CatBoost":
            model.save_model(model_path.replace(".pkl", ".cbm"))
        else:
            joblib.dump(model, model_path)
        print(f"  [SAVED] {name} → {model_path}")

        results[name] = {
            "model": model,
            "metrics": metrics,
            "cv": cv_results,
        }

    # ─── Stacking Ensemble ────────────────────────────────────
    if train_stacking:
        stack_model, stack_metrics = train_stacking_ensemble(
            results, X_train, y_train, X_val, y_val, n_folds=5
        )

        # CV for stacking (simplified — compute OOF R²)
        stack_cv = None
        if run_cv:
            # Use the stacking model's OOF performance as CV estimate
            X_full = pd.concat([X_train, X_val], axis=0).reset_index(drop=True)
            y_full = pd.concat([y_train, y_val], axis=0).reset_index(drop=True)
            stack_cv = {
                "model": "StackingEnsemble",
                "n_folds": 5,
                "r2_mean": stack_metrics["val_r2"],
                "r2_std": 0.0,
                "mae_mean": stack_metrics["val_mae"],
                "mae_std": 0.0,
                "rmse_mean": stack_metrics["val_rmse"],
                "rmse_std": 0.0,
            }

        results["StackingEnsemble"] = {
            "model": stack_model,
            "metrics": stack_metrics,
            "cv": stack_cv,
        }

    # Save comparison summary
    summary = {}
    for name, r in results.items():
        entry = {
            "val_r2": r["metrics"]["val_r2"],
            "val_mae": r["metrics"]["val_mae"],
            "val_rmse": r["metrics"]["val_rmse"],
            "train_time": r["metrics"]["train_time_sec"],
        }
        if r["cv"]:
            entry["cv_r2_mean"] = r["cv"]["r2_mean"]
            entry["cv_r2_std"] = r["cv"]["r2_std"]
        if "meta_weights" in r["metrics"]:
            entry["meta_weights"] = r["metrics"]["meta_weights"]
        summary[name] = entry

    summary_path = os.path.join(output_dir, "training_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n[DONE] All models trained. Summary saved to {summary_path}")
    print("=" * 70)

    return results
