"""
MaterialFinal — Archived Superconducting Tc Pipeline
=====================================================
Run the original ML workflow end-to-end:
  1. Load UCI Superconductivity Dataset (21,263 materials)
  2. Engineer legacy composition-proxy features
  3. Train stacking ensemble (RF + NN → XGBoost Judge)
  4. Evaluate on held-out test set
  5. SHAP explainability analysis
  6. Generate legacy exploratory proxy ranking (not device validated)
  7. Generate publication-quality figures

Usage:
    python run_pipeline.py              # Full pipeline
    python run_pipeline.py --quick      # Skip CV (faster)
    python run_pipeline.py --no-nn      # Skip neural network
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "True"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"
import sys
import json
import time
import argparse
import numpy as np

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if hasattr(obj, 'item'):
            return obj.item()
        if hasattr(obj, 'tolist'):
            return obj.tolist()
        return super().default(obj)

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_loader import load_and_prepare
from src.feature_engineering import engineer_splits
from src.stacking import StackingPipeline
from src.evaluate import evaluate_on_test
from src.explainability import run_explainability
from src.rank_materials import rank_materials
from src.visualize import generate_all_plots


def main():
    parser = argparse.ArgumentParser(description="Transmon Qubit Materials Screening Pipeline")
    parser.add_argument("--quick", action="store_true", help="Skip cross-validation (faster)")
    parser.add_argument("--no-nn", action="store_true", help="Skip neural network (fastest)")
    parser.add_argument("--n-folds", type=int, default=5, help="Number of K-Fold splits (default: 5)")
    parser.add_argument("--nn-epochs", type=int, default=300, help="Max NN epochs (default: 300)")
    parser.add_argument("--output", default="results", help="Output directory")
    args = parser.parse_args()

    start_time = time.time()

    print("\n" + "╔" + "═" * 68 + "╗")
    print("║  TRANSMON QUBIT MATERIALS SCREENING — ML PIPELINE               ║")
    print("║  Engineering Quantum Coherence via Data-Driven Material Design   ║")
    print("╚" + "═" * 68 + "╝")

    os.makedirs(args.output, exist_ok=True)

    # ─── Step 1: Data Loading ─────────────────────────────────────
    print("\n▶ Step 1/7: Loading and preparing dataset...")
    splits, feature_names, dataset_info = load_and_prepare()
    formula_splits = dataset_info.get("formula_splits")

    # ─── Step 2: Feature Engineering ──────────────────────────────
    print("\n▶ Step 2/7: Engineering physics-informed features...")
    eng_splits, scaler, feature_info = engineer_splits(splits)

    # ─── Step 3: Stacking Pipeline ────────────────────────────────
    print("\n▶ Step 3/7: Training stacking ensemble...")
    X_train, y_train = eng_splits["train"]
    X_val, y_val = eng_splits["val"]

    pipeline = StackingPipeline(
        n_splits=args.n_folds,
        embedding_dim=32,
        nn_epochs=args.nn_epochs,
        skip_nn=args.no_nn,
    )
    pipeline.fit(X_train, y_train, X_val, y_val)

    # Save pipeline
    pipeline.save(output_dir=os.path.join(args.output, "models"))

    # ─── Step 4: Test Evaluation ──────────────────────────────────
    print("\n▶ Step 4/7: Evaluating on test set...")
    X_test, y_test = eng_splits["test"]

    # Evaluate both judges
    from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

    y_test_flat = y_test.values.ravel() if hasattr(y_test, "values") else y_test.ravel()

    test_metrics = {}
    predictions = {}
    for judge_name, judge_key in [("XGBoost_Judge", "xgb"), ("Ridge_Judge", "ridge")]:
        pred = pipeline.predict(X_test, judge=judge_key)
        predictions[judge_name] = pred
        test_metrics[judge_name] = {
            "test_r2": float(r2_score(y_test_flat, pred)),
            "test_mae": float(mean_absolute_error(y_test_flat, pred)),
            "test_rmse": float(np.sqrt(mean_squared_error(y_test_flat, pred))),
        }

    # Also evaluate RF alone (no stacking) for comparison
    rf_pred = pipeline.rf_final.predict(X_test)
    predictions["RF_Alone"] = rf_pred
    test_metrics["RF_Alone"] = {
        "test_r2": float(r2_score(y_test_flat, rf_pred)),
        "test_mae": float(mean_absolute_error(y_test_flat, rf_pred)),
        "test_rmse": float(np.sqrt(mean_squared_error(y_test_flat, rf_pred))),
    }

    print(f"\n  ┌─── TEST SET RESULTS ──────────────────────────┐")
    for name, m in test_metrics.items():
        marker = "★" if m["test_r2"] == max(tm["test_r2"] for tm in test_metrics.values()) else " "
        print(f"  │ {marker} {name:<16} R²={m['test_r2']:.4f}  MAE={m['test_mae']:.2f}K │")
    print(f"  └────────────────────────────────────────────────┘")

    best_model_name = max(test_metrics, key=lambda k: test_metrics[k]["test_r2"])
    print(f"\n  🏆 Best: {best_model_name} (R² = {test_metrics[best_model_name]['test_r2']:.4f})")

    eval_data = {
        "test_metrics": test_metrics,
        "best_model": best_model_name,
        "actual": y_test_flat,
        "predictions": predictions,
    }

    # Save test results
    with open(os.path.join(args.output, "test_evaluation.json"), "w") as f:
        json.dump({
            "stage1_metrics": pipeline.stage1_metrics,
            "stage2_metrics": {k: v for k, v in pipeline.stage2_metrics.items()
                              if isinstance(v, (int, float, str))},
            "test_metrics": test_metrics,
            "best_model": best_model_name,
        }, f, indent=2, cls=NumpyEncoder)

    # ─── Step 5: Leakage Diagnostic ──────────────────────────────
    print("\n▶ Step 5/7: Running leakage diagnostic...")
    diagnostic = pipeline.leakage_diagnostic(X_train, y_train)

    with open(os.path.join(args.output, "leakage_diagnostic.json"), "w") as f:
        json.dump(diagnostic, f, indent=2, cls=NumpyEncoder)

    # ─── Step 6: Explainability ──────────────────────────────────
    print("\n▶ Step 6/7: Explainability analysis...")

    # Build results dict compatible with explainability module
    # Use RF and XGBoost judge for SHAP (tree-based models)
    results = {}
    if pipeline.rf_final is not None:
        results["RandomForest"] = {
            "model": pipeline.rf_final,
            "metrics": {"val_r2": pipeline.stage1_metrics.get("rf_oof_r2", 0)},
            "cv": None,
        }
    results["XGBoost"] = {
        "model": pipeline.xgb_judge,
        "metrics": pipeline.stage2_metrics,
        "cv": None,
    }

    try:
        explain_results = run_explainability(results, eng_splits, feature_info,
                                             output_dir=args.output)
    except Exception as e:
        print(f"  [WARN] Explainability analysis failed: {e}")
        explain_results = {}

    # ─── Step 7: Material Ranking ─────────────────────────────────
    print("\n▶ Step 7/7: Legacy exploratory proxy ranking (not device validated)...")

    # Use stacking pipeline for ranking predictions
    # Wrap pipeline so it has a .predict() compatible with rank_materials
    class PipelineWrapper:
        """Wrapper to make StackingPipeline compatible with rank_materials."""
        def __init__(self, pipeline):
            self._pipeline = pipeline
        def predict(self, X):
            return self._pipeline.predict(X, judge="xgb")

    ranking_results = {
        best_model_name: {
            "model": PipelineWrapper(pipeline),
            "metrics": {"val_r2": pipeline.stage2_metrics.get("xgb_val_r2", 0)},
            "cv": None,
        }
    }

    try:
        ranking, scores, stats = rank_materials(
            ranking_results, eng_splits, feature_info,
            formula_splits=formula_splits,
            output_dir=args.output,
        )
    except Exception as e:
        print(f"  [WARN] Ranking failed: {e}")
        import traceback
        traceback.print_exc()
        ranking = None
        stats = {
            "total_materials": dataset_info["total_samples"],
            "score_max": 0,
            "top10_avg_tc": 0,
        }

    # ─── Pipeline Complete ────────────────────────────────────────
    elapsed = time.time() - start_time

    print("\n" + "╔" + "═" * 68 + "╗")
    print("║  PIPELINE COMPLETE                                              ║")
    print(f"║  Total time: {elapsed:.1f}s" + " " * (53 - len(f"{elapsed:.1f}")) + "║")
    print(f"║  Materials screened: {dataset_info['total_samples']}" + " " * (46 - len(str(dataset_info['total_samples']))) + "║")
    print(f"║  Best model: {best_model_name} (R² = {test_metrics[best_model_name]['test_r2']:.4f})" + " " * 20 + "║")
    print("╚" + "═" * 68 + "╝")

    # Save full summary
    summary = {
        "pipeline_version": "3.1-stacking-fixed",
        "architecture": "RF + NN → XGBoost/Ridge Judge (33-feature meta-matrix)",
        "elapsed_seconds": elapsed,
        "total_materials": dataset_info["total_samples"],
        "feature_counts": {
            "original": feature_info["original_count"],
            "engineered": feature_info["engineered_count"],
            "total_input": feature_info["total_count"],
            "meta_matrix": pipeline.stage2_metrics.get("meta_matrix_dim", 0),
        },
        "stage1_rf_oof_r2": pipeline.stage1_metrics.get("rf_oof_r2", 0),
        "stage1_nn_oof_r2": pipeline.stage1_metrics.get("nn_oof_r2", 0),
        "stage2_xgb_val_r2": pipeline.stage2_metrics.get("xgb_val_r2", 0),
        "stage2_ridge_val_r2": pipeline.stage2_metrics.get("ridge_val_r2", 0),
        "test_metrics": test_metrics,
        "best_model": best_model_name,
        "leakage_diagnostic": diagnostic,
    }

    with open(os.path.join(args.output, "training_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, cls=NumpyEncoder)

    print(f"\n[DONE] All results saved to {args.output}/")


if __name__ == "__main__":
    main()
