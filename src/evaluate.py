"""
Evaluation Module
=================
Model comparison, test set evaluation, and statistical analysis.
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def evaluate_on_test(results, splits, output_dir="results"):
    """Evaluate all models on held-out test set."""
    print("\n" + "=" * 70)
    print("  TEST SET EVALUATION")
    print("=" * 70)
    
    X_test, y_test = splits["test"]
    y_test_flat = y_test.values.ravel() if hasattr(y_test, "values") else y_test.ravel()
    
    test_metrics = {}
    predictions = {}
    
    for name, r in results.items():
        model = r["model"]
        pred = model.predict(X_test)
        predictions[name] = pred
        
        metrics = {
            "test_r2": float(r2_score(y_test_flat, pred)),
            "test_mae": float(mean_absolute_error(y_test_flat, pred)),
            "test_rmse": float(np.sqrt(mean_squared_error(y_test_flat, pred))),
            "test_mape": float(np.mean(np.abs((y_test_flat - pred) / (y_test_flat + 1e-10))) * 100),
        }
        test_metrics[name] = metrics
        
        print(f"\n  {name}:")
        print(f"    R²   = {metrics['test_r2']:.4f}")
        print(f"    MAE  = {metrics['test_mae']:.2f} K")
        print(f"    RMSE = {metrics['test_rmse']:.2f} K")
        print(f"    MAPE = {metrics['test_mape']:.1f}%")
    
    # Comparison table
    print(f"\n{'─' * 65}")
    print(f"  {'Model':<18} {'R²':>8} {'MAE (K)':>10} {'RMSE (K)':>10} {'MAPE %':>8}")
    print(f"{'─' * 65}")
    for name, m in test_metrics.items():
        print(f"  {name:<18} {m['test_r2']:>8.4f} {m['test_mae']:>10.2f} {m['test_rmse']:>10.2f} {m['test_mape']:>8.1f}")
    print(f"{'─' * 65}")
    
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


def generate_comparison_table(results, eval_data, output_dir="results"):
    """Generate a comprehensive comparison table for the paper."""
    rows = []
    for name in results:
        row = {"Model": name}
        
        # Validation metrics
        m = results[name]["metrics"]
        row["Val R²"] = f"{m['val_r2']:.4f}"
        row["Val MAE (K)"] = f"{m['val_mae']:.2f}"
        row["Val RMSE (K)"] = f"{m['val_rmse']:.2f}"
        
        # CV metrics
        cv = results[name].get("cv")
        if cv:
            row["CV R² (mean±std)"] = f"{cv['r2_mean']:.4f}±{cv['r2_std']:.4f}"
        
        # Test metrics
        tm = eval_data["test_metrics"].get(name, {})
        row["Test R²"] = f"{tm.get('test_r2', 0):.4f}"
        row["Test MAE (K)"] = f"{tm.get('test_mae', 0):.2f}"
        row["Test RMSE (K)"] = f"{tm.get('test_rmse', 0):.2f}"
        
        # Training time
        row["Train Time (s)"] = f"{m['train_time_sec']:.1f}"
        
        rows.append(row)
    
    table_df = pd.DataFrame(rows)
    table_path = os.path.join(output_dir, "model_comparison_table.csv")
    table_df.to_csv(table_path, index=False)
    
    print("\n  Paper-Ready Model Comparison:")
    print(table_df.to_string(index=False))
    
    return table_df
