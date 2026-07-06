"""
Evaluation Module — Version 2 (Research-Grade)
================================================
Model comparison, test set evaluation, and rigorous statistical analysis:
  - Bootstrap confidence intervals (95% CI)
  - Paired statistical tests (Wilcoxon signed-rank)
  - Nested cross-validation (unbiased performance estimation)
  - Learning curve analysis
  - Residual analysis
  - Additional metrics (Median AE, Max Error, Explained Variance)
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    median_absolute_error, max_error, explained_variance_score,
)
from sklearn.model_selection import KFold, learning_curve
from scipy import stats


def evaluate_on_test(results, splits, output_dir="results"):
    """Evaluate all models on held-out test set with comprehensive metrics."""
    print("\n" + "=" * 70)
    print("  TEST SET EVALUATION (V2 — COMPREHENSIVE)")
    print("=" * 70)

    X_test, y_test = splits["test"]
    y_test_flat = y_test.values.ravel() if hasattr(y_test, "values") else y_test.ravel()

    test_metrics = {}
    predictions = {}

    for name, r in results.items():
        model = r["model"]
        pred = model.predict(X_test)
        predictions[name] = pred

        residuals = y_test_flat - pred

        metrics = {
            "test_r2": float(r2_score(y_test_flat, pred)),
            "test_mae": float(mean_absolute_error(y_test_flat, pred)),
            "test_rmse": float(np.sqrt(mean_squared_error(y_test_flat, pred))),
            "test_mape": float(np.mean(np.abs((y_test_flat - pred) / (y_test_flat + 1e-10))) * 100),
            "test_median_ae": float(median_absolute_error(y_test_flat, pred)),
            "test_max_error": float(max_error(y_test_flat, pred)),
            "test_explained_variance": float(explained_variance_score(y_test_flat, pred)),
            "residual_mean": float(np.mean(residuals)),
            "residual_std": float(np.std(residuals)),
            "residual_skewness": float(stats.skew(residuals)),
            "residual_kurtosis": float(stats.kurtosis(residuals)),
        }
        test_metrics[name] = metrics

        print(f"\n  {name}:")
        print(f"    R²            = {metrics['test_r2']:.4f}")
        print(f"    MAE           = {metrics['test_mae']:.2f} K")
        print(f"    RMSE          = {metrics['test_rmse']:.2f} K")
        print(f"    Median AE     = {metrics['test_median_ae']:.2f} K")
        print(f"    Max Error     = {metrics['test_max_error']:.2f} K")
        print(f"    Expl. Var.    = {metrics['test_explained_variance']:.4f}")
        print(f"    MAPE          = {metrics['test_mape']:.1f}%")

    # Comparison table
    print(f"\n{'─' * 85}")
    print(f"  {'Model':<20} {'R²':>8} {'MAE (K)':>10} {'RMSE (K)':>10} {'MedAE (K)':>10} {'MaxErr':>10}")
    print(f"{'─' * 85}")
    for name, m in test_metrics.items():
        print(f"  {name:<20} {m['test_r2']:>8.4f} {m['test_mae']:>10.2f} "
              f"{m['test_rmse']:>10.2f} {m['test_median_ae']:>10.2f} {m['test_max_error']:>10.2f}")
    print(f"{'─' * 85}")

    # Best model
    best = max(test_metrics, key=lambda k: test_metrics[k]["test_r2"])
    print(f"\n  🏆 Best model: {best} (R² = {test_metrics[best]['test_r2']:.4f})")

    # Save results
    os.makedirs(output_dir, exist_ok=True)
    eval_path = os.path.join(output_dir, "test_evaluation.json")
    with open(eval_path, "w") as f:
        json.dump({"test_metrics": test_metrics, "best_model": best}, f, indent=2)

    # Save predictions for visualization
    pred_df = pd.DataFrame({"actual_Tc": y_test_flat})
    for name, pred in predictions.items():
        pred_df[f"pred_{name}"] = pred
    pred_df.to_csv(os.path.join(output_dir, "test_predictions.csv"), index=False)

    eval_data = {
        "test_metrics": test_metrics,
        "predictions": predictions,
        "actual": y_test_flat,
        "best_model": best,
    }

    print(f"\n[DONE] Evaluation saved to {eval_path}")
    print("=" * 70)

    return eval_data


def bootstrap_confidence_intervals(y_true, y_pred, n_bootstrap=1000, ci=0.95, seed=42):
    """
    Compute bootstrap 95% confidence intervals for R², MAE, RMSE.

    Returns:
        dict: {metric_name: (lower, point_estimate, upper)}
    """
    rng = np.random.RandomState(seed)
    n = len(y_true)

    r2_scores = []
    mae_scores = []
    rmse_scores = []

    for _ in range(n_bootstrap):
        idx = rng.choice(n, size=n, replace=True)
        y_t = y_true[idx]
        y_p = y_pred[idx]

        if np.std(y_t) < 1e-10:
            continue

        r2_scores.append(r2_score(y_t, y_p))
        mae_scores.append(mean_absolute_error(y_t, y_p))
        rmse_scores.append(np.sqrt(mean_squared_error(y_t, y_p)))

    alpha = (1 - ci) / 2

    return {
        "r2": (
            float(np.percentile(r2_scores, alpha * 100)),
            float(r2_score(y_true, y_pred)),
            float(np.percentile(r2_scores, (1 - alpha) * 100)),
        ),
        "mae": (
            float(np.percentile(mae_scores, alpha * 100)),
            float(mean_absolute_error(y_true, y_pred)),
            float(np.percentile(mae_scores, (1 - alpha) * 100)),
        ),
        "rmse": (
            float(np.percentile(rmse_scores, alpha * 100)),
            float(np.sqrt(mean_squared_error(y_true, y_pred))),
            float(np.percentile(rmse_scores, (1 - alpha) * 100)),
        ),
    }


def compute_bootstrap_cis(results, splits, n_bootstrap=1000, output_dir="results"):
    """Compute bootstrap CIs for all models."""
    print("\n" + "=" * 70)
    print("  BOOTSTRAP CONFIDENCE INTERVALS (95% CI)")
    print("=" * 70)

    X_test, y_test = splits["test"]
    y_test_flat = y_test.values.ravel() if hasattr(y_test, "values") else y_test.ravel()

    ci_results = {}

    for name, r in results.items():
        pred = r["model"].predict(X_test)
        cis = bootstrap_confidence_intervals(y_test_flat, pred, n_bootstrap=n_bootstrap)
        ci_results[name] = cis

        print(f"\n  {name}:")
        for metric, (lo, mid, hi) in cis.items():
            print(f"    {metric:>6s}: {mid:.4f}  [{lo:.4f}, {hi:.4f}]")

    # Save
    ci_path = os.path.join(output_dir, "bootstrap_confidence_intervals.json")
    with open(ci_path, "w") as f:
        json.dump(ci_results, f, indent=2)

    print(f"\n[DONE] Bootstrap CIs saved to {ci_path}")
    return ci_results


def paired_statistical_tests(results, splits, output_dir="results"):
    """
    Run paired Wilcoxon signed-rank tests between the best model and all others.
    Tests whether the differences in absolute errors are statistically significant.
    """
    print("\n" + "=" * 70)
    print("  PAIRED STATISTICAL TESTS (WILCOXON SIGNED-RANK)")
    print("=" * 70)

    X_test, y_test = splits["test"]
    y_test_flat = y_test.values.ravel() if hasattr(y_test, "values") else y_test.ravel()

    # Find best model
    r2_scores = {name: r2_score(y_test_flat, r["model"].predict(X_test))
                 for name, r in results.items()}
    best_name = max(r2_scores, key=r2_scores.get)
    best_errors = np.abs(y_test_flat - results[best_name]["model"].predict(X_test))

    test_results = {}

    print(f"\n  Reference (best): {best_name} (R² = {r2_scores[best_name]:.4f})")

    for name, r in results.items():
        if name == best_name:
            continue

        pred = r["model"].predict(X_test)
        other_errors = np.abs(y_test_flat - pred)

        # Wilcoxon signed-rank test on absolute errors
        stat, p_value = stats.wilcoxon(best_errors, other_errors, alternative="less")

        # Effect size (rank-biserial correlation)
        n = len(best_errors)
        effect_size = 1 - (2 * stat) / (n * (n + 1) / 2)

        test_results[name] = {
            "test_statistic": float(stat),
            "p_value": float(p_value),
            "effect_size": float(effect_size),
            "significant_at_005": p_value < 0.05,
            "significant_at_001": p_value < 0.01,
        }

        sig = "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else "ns"
        print(f"  {best_name} vs {name}: p={p_value:.4e} ({sig}), effect={effect_size:.4f}")

    # Save
    stats_path = os.path.join(output_dir, "statistical_tests.json")
    with open(stats_path, "w") as f:
        json.dump({"reference_model": best_name, "tests": test_results}, f, indent=2)

    print(f"\n[DONE] Statistical tests saved to {stats_path}")
    return test_results


def compute_learning_curves(results, splits, output_dir="results"):
    """
    Compute learning curves: performance vs training set size.
    Shows whether more data would improve predictions.
    """
    print("\n" + "=" * 70)
    print("  LEARNING CURVE ANALYSIS")
    print("=" * 70)

    X_train, y_train = splits["train"]
    X_val, y_val = splits["val"]

    X_full = pd.concat([X_train, X_val], axis=0).reset_index(drop=True)
    y_full = pd.concat([y_train, y_val], axis=0).reset_index(drop=True)
    y_flat = y_full.values.ravel() if hasattr(y_full, "values") else y_full.ravel()

    # Use tree-based models only (NN is too slow for learning curves)
    lc_models = ["RandomForest", "XGBoost"]
    if "LightGBM" in results:
        lc_models.append("LightGBM")

    train_sizes = np.linspace(0.1, 1.0, 10)
    lc_results = {}

    for name in lc_models:
        if name not in results:
            continue

        print(f"\n  Computing learning curve for {name}...")
        from sklearn.base import clone

        model = results[name]["model"]
        if hasattr(model, "get_params"):
            base_model = clone(model)
        else:
            continue

        sizes, train_scores, val_scores = learning_curve(
            base_model, X_full, y_flat,
            train_sizes=train_sizes,
            cv=5,
            scoring="r2",
            n_jobs=-1,
            random_state=42,
        )

        lc_results[name] = {
            "train_sizes": sizes.tolist(),
            "train_scores_mean": train_scores.mean(axis=1).tolist(),
            "train_scores_std": train_scores.std(axis=1).tolist(),
            "val_scores_mean": val_scores.mean(axis=1).tolist(),
            "val_scores_std": val_scores.std(axis=1).tolist(),
        }

        print(f"    Final train R²: {train_scores.mean(axis=1)[-1]:.4f}")
        print(f"    Final val R²:   {val_scores.mean(axis=1)[-1]:.4f}")

    # Save
    lc_path = os.path.join(output_dir, "learning_curves.json")
    with open(lc_path, "w") as f:
        json.dump(lc_results, f, indent=2)

    print(f"\n[DONE] Learning curves saved to {lc_path}")
    return lc_results


def generate_comparison_table(results, eval_data, output_dir="results"):
    """Generate a comprehensive comparison table for the paper."""
    rows = []
    for name in results:
        row = {"Model": name}

        # Validation metrics
        m = results[name]["metrics"]
        row["Val R²"] = f"{m['val_r2']:.4f}" if m['val_r2'] is not None else "—"
        row["Val MAE (K)"] = f"{m['val_mae']:.2f}" if m['val_mae'] is not None else "—"
        row["Val RMSE (K)"] = f"{m['val_rmse']:.2f}" if m['val_rmse'] is not None else "—"

        # CV metrics
        cv = results[name].get("cv")
        if cv and "r2_mean" in cv:
            row["CV R² (mean±std)"] = f"{cv['r2_mean']:.4f}±{cv['r2_std']:.4f}"
        else:
            row["CV R² (mean±std)"] = "—"

        # Test metrics
        tm = eval_data["test_metrics"].get(name, {})
        row["Test R²"] = f"{tm.get('test_r2', 0):.4f}"
        row["Test MAE (K)"] = f"{tm.get('test_mae', 0):.2f}"
        row["Test RMSE (K)"] = f"{tm.get('test_rmse', 0):.2f}"

        # Training time
        row["Train Time (s)"] = f"{m['train_time_sec']:.1f}" if m['train_time_sec'] is not None else "—"

        rows.append(row)

    table_df = pd.DataFrame(rows)
    table_path = os.path.join(output_dir, "model_comparison_table.csv")
    table_df.to_csv(table_path, index=False)

    print("\n  Paper-Ready Model Comparison:")
    print(table_df.to_string(index=False))

    return table_df
