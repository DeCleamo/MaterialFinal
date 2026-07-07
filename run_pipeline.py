"""
Transmon Qubit Materials Screening — Stacked Generalization Pipeline
=====================================================================
Run the entire ML pipeline end-to-end using stacked generalization:

  Stage 1: Load data + engineer features (UCI + matminer + physics)
  Stage 2: OOF feature extraction (RF predictions + NN embeddings)
  Stage 3: Assemble meta-fusion matrix
  Stage 4: Train XGBoost judge on meta-matrix
  Stage 5: Evaluate, explain, rank, visualize

Architecture: [RF + NN] → XGBoost Judge
  - Random Forest generates scalar Tc predictions via OOF
  - Neural Network generates 32-dim latent embeddings via OOF
  - XGBoost judge sees original features + matminer + physics + embeddings + RF guess

Usage:
    # Standard mode (full stacking pipeline)
    python run_pipeline.py

    # Quick mode (skip NN, RF-only stacking)
    python run_pipeline.py --quick

    # Skip matminer (use manual composition features instead)
    python run_pipeline.py --no-matminer

    # Custom configuration
    python run_pipeline.py --n-folds 10 --embedding-dim 64 --output results_v3

Google Colab:
    !pip install -r requirements.txt
    !python run_pipeline.py
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "True"
import sys
import json
import time
import argparse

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
from src.stacking_pipeline import StackingPipeline
from src.explainability import run_explainability
from src.rank_materials import rank_materials
from src.visualize import generate_all_plots


def compute_matminer_features(splits, use_matminer=True):
    """
    Compute matminer composition features for all splits.

    Tries matminer first; falls back to manual features if unavailable.

    Args:
        splits: dict with train/val/test splits
        use_matminer: whether to attempt matminer (set False with --no-matminer)

    Returns:
        dict: {split_name: matminer_features_df} or None
    """
    if not use_matminer:
        print("\n[MATMINER] Skipped (--no-matminer flag)")
        # Use manual fallback
        from src.matminer_features import compute_manual_composition_features
        mm_dict = {}
        for name, (X, y) in splits.items():
            mm_dict[name] = compute_manual_composition_features(X)
        return mm_dict

    try:
        from src.matminer_features import (
            load_superconductors_with_formulas,
            featurize_compositions,
            compute_manual_composition_features,
        )

        # Try loading dataset with formulas
        mm_df = load_superconductors_with_formulas()

        if mm_df is not None and "formula" in mm_df.columns:
            # We have formulas — run full matminer featurization
            # Note: The matminer dataset may have different row ordering than UCI
            # We featurize the full dataset and align by index later
            print("\n[MATMINER] Running full composition featurization...")
            all_formulas = mm_df["formula"]
            all_mm_features = featurize_compositions(all_formulas)

            # The matminer dataset should align with UCI by index
            # Split matminer features to match our train/val/test splits
            mm_dict = {}
            for name, (X, y) in splits.items():
                # Reindex matminer features to match split indices
                split_mm = all_mm_features.reindex(X.index)
                split_mm = split_mm.fillna(all_mm_features.median())
                mm_dict[name] = split_mm.reset_index(drop=True)

            return mm_dict
        else:
            # No formulas available — use manual fallback
            print("[MATMINER] No formula column found — using manual fallback")
            mm_dict = {}
            for name, (X, y) in splits.items():
                mm_dict[name] = compute_manual_composition_features(X)
            return mm_dict

    except ImportError:
        print("[MATMINER] matminer not installed — using manual fallback")
        from src.matminer_features import compute_manual_composition_features
        mm_dict = {}
        for name, (X, y) in splits.items():
            mm_dict[name] = compute_manual_composition_features(X)
        return mm_dict
    except Exception as e:
        print(f"[MATMINER] Error: {e} — using manual fallback")
        from src.matminer_features import compute_manual_composition_features
        mm_dict = {}
        for name, (X, y) in splits.items():
            mm_dict[name] = compute_manual_composition_features(X)
        return mm_dict


def export_dashboard_data(pipeline, eval_data, explain_results, ranking, stats,
                          output_dir="dashboard/data"):
    """Export all results as JSON for the web dashboard."""
    os.makedirs(output_dir, exist_ok=True)

    # 1. Model metrics (Stage 1 + Stage 3)
    model_metrics = {
        "RandomForest_Stage1": {
            "oof_r2": pipeline.stage1_metrics.get("rf_oof_r2", 0),
            "role": "Feature extractor (scalar Tc prediction)",
        },
        "NeuralNetwork_Stage1": {
            "oof_r2": pipeline.stage1_metrics.get("nn_oof_r2", 0),
            "role": "Feature extractor (32-dim embedding)",
        },
        "XGBoost_Judge": {
            "val_r2": pipeline.stage3_metrics.get("val_r2", 0),
            "val_mae": pipeline.stage3_metrics.get("val_mae", 0),
            "val_rmse": pipeline.stage3_metrics.get("val_rmse", 0),
            "train_r2": pipeline.stage3_metrics.get("train_r2", 0),
            "role": "Judge (final predictor)",
        },
    }

    # Add test metrics
    if eval_data and "test_metrics" in eval_data:
        for name, tm in eval_data["test_metrics"].items():
            if name in model_metrics:
                model_metrics[name].update(tm)

    with open(os.path.join(output_dir, "model_metrics.json"), "w") as f:
        json.dump(model_metrics, f, indent=2, cls=NumpyEncoder)

    # 2. Feature importance (from XGBoost judge)
    feat_imp = pipeline.get_feature_importance()
    top_features = dict(list(feat_imp.items())[:30])
    with open(os.path.join(output_dir, "feature_importance.json"), "w") as f:
        json.dump({
            "XGBoost_Judge": {
                "features": list(top_features.keys()),
                "importances": list(top_features.values()),
            }
        }, f, indent=2, cls=NumpyEncoder)

    # 3. Channel importance
    if explain_results and "channel_importance" in explain_results:
        with open(os.path.join(output_dir, "channel_importance.json"), "w") as f:
            json.dump(explain_results["channel_importance"], f, indent=2, cls=NumpyEncoder)

    # 4. Top 50 candidates
    top50 = ranking.head(50)
    candidates = []
    for _, row in top50.iterrows():
        c = {
            "rank": int(row["rank"]),
            "predicted_Tc_K": round(float(row["predicted_Tc_K"]), 1),
            "actual_Tc_K": round(float(row["actual_Tc_K"]), 1),
            "qubit_suitability_score": round(float(row["qubit_suitability_score"]), 4),
        }
        for col in row.index:
            if col.endswith("_score") and col != "qubit_suitability_score":
                c[col] = round(float(row[col]), 4)
        candidates.append(c)

    with open(os.path.join(output_dir, "top_candidates.json"), "w") as f:
        json.dump(candidates, f, indent=2, cls=NumpyEncoder)

    # 5. Summary stats
    summary = {
        "total_materials": stats["total_materials"],
        "best_model": "XGBoost_Judge",
        "best_r2": pipeline.stage3_metrics.get("val_r2", 0),
        "top_score": stats["score_max"],
        "top10_avg_tc": stats["top10_avg_tc"],
        "pipeline_version": "3.0-stacking",
        "architecture": "RF + NN → XGBoost Judge",
    }
    with open(os.path.join(output_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, cls=NumpyEncoder)

    print(f"\n[EXPORT] Dashboard data saved to {output_dir}/")


def main():
    parser = argparse.ArgumentParser(
        description="Transmon Qubit Materials Screening — Stacked Generalization Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_pipeline.py                           # Standard mode (full stacking)
  python run_pipeline.py --quick                   # Quick mode (skip NN)
  python run_pipeline.py --no-matminer             # Skip matminer features
  python run_pipeline.py --n-folds 10              # 10-fold OOF
  python run_pipeline.py --embedding-dim 64        # 64-dim NN embeddings
        """
    )
    parser.add_argument("--quick", action="store_true",
                       help="Quick mode: skip NN embedding (RF-only stacking, fastest)")
    parser.add_argument("--no-nn", action="store_true",
                       help="Skip neural network (same as --quick)")
    parser.add_argument("--no-matminer", action="store_true",
                       help="Skip matminer features, use manual composition fallback")
    parser.add_argument("--n-folds", type=int, default=5,
                       help="Number of OOF folds for Stage 1 (default: 5)")
    parser.add_argument("--embedding-dim", type=int, default=32,
                       help="NN embedding dimension (default: 32)")
    parser.add_argument("--nn-epochs", type=int, default=300,
                       help="NN training epochs (default: 300)")
    parser.add_argument("--output", default="results",
                       help="Output directory (default: results)")
    args = parser.parse_args()

    skip_nn = args.quick or args.no_nn
    start_time = time.time()

    print("\n" + "╔" + "═" * 68 + "╗")
    print("║  TRANSMON QUBIT MATERIALS SCREENING — STACKING PIPELINE          ║")
    print("║  Architecture: [RF + NN] → XGBoost Judge                        ║")
    print("║  Leakage prevention: Out-of-Fold (Wolpert, 1992)                ║")
    print("╚" + "═" * 68 + "╝")

    os.makedirs(args.output, exist_ok=True)

    # ─── Step 1: Data Loading ─────────────────────────────────────
    print("\n▶ Step 1/8: Loading data...")
    splits, feature_names, dataset_info = load_and_prepare()

    # ─── Step 2: Matminer Features ────────────────────────────────
    print("\n▶ Step 2/8: Computing matminer composition features...")
    mm_features = compute_matminer_features(splits, use_matminer=not args.no_matminer)

    # ─── Step 3: Feature Engineering ──────────────────────────────
    print("\n▶ Step 3/8: Engineering physics-informed features...")
    eng_splits, scaler, feature_info = engineer_splits(
        splits,
        matminer_features_dict=mm_features,
    )

    # ─── Step 4: Stacking Pipeline ────────────────────────────────
    print("\n▶ Step 4/8: Running stacking pipeline...")
    X_train, y_train = eng_splits["train"]
    X_val, y_val = eng_splits["val"]

    pipeline = StackingPipeline(
        n_splits=args.n_folds,
        embedding_dim=args.embedding_dim,
        nn_epochs=args.nn_epochs,
    )
    pipeline.fit(X_train, y_train, X_val, y_val, skip_nn=skip_nn)

    # Save pipeline
    pipeline.save(output_dir=os.path.join(args.output, "models"))

    # ─── Step 5: Test Evaluation ──────────────────────────────────
    print("\n▶ Step 5/8: Evaluating on test set...")
    X_test, y_test = eng_splits["test"]
    test_pred = pipeline.predict(X_test)

    from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
    import numpy as np

    y_test_flat = y_test.values.ravel() if hasattr(y_test, "values") else y_test.ravel()
    test_metrics = {
        "test_r2": r2_score(y_test_flat, test_pred),
        "test_mae": mean_absolute_error(y_test_flat, test_pred),
        "test_rmse": np.sqrt(mean_squared_error(y_test_flat, test_pred)),
    }

    print(f"\n  ┌─── TEST SET RESULTS ──────────────────────────┐")
    print(f"  │  Test R²:   {test_metrics['test_r2']:.4f}                           │")
    print(f"  │  Test MAE:  {test_metrics['test_mae']:.2f} K                          │")
    print(f"  │  Test RMSE: {test_metrics['test_rmse']:.2f} K                         │")
    print(f"  └────────────────────────────────────────────────┘")

    eval_data = {
        "test_metrics": {"XGBoost_Judge": test_metrics},
        "best_model": "XGBoost_Judge",
        "actual": y_test_flat,
        "predictions": {"XGBoost_Judge": test_pred},
    }

    # Save test results
    with open(os.path.join(args.output, "test_evaluation.json"), "w") as f:
        json.dump({
            "stage1_metrics": pipeline.stage1_metrics,
            "stage3_val_metrics": {k: v for k, v in pipeline.stage3_metrics.items()
                                   if isinstance(v, (int, float, str))},
            "test_metrics": test_metrics,
        }, f, indent=2, cls=NumpyEncoder)

    # ─── Step 6: Leakage Diagnostic ──────────────────────────────
    print("\n▶ Step 6/8: Running leakage diagnostic...")
    diagnostic = pipeline.leakage_diagnostic(X_train, y_train)

    with open(os.path.join(args.output, "leakage_diagnostic.json"), "w") as f:
        json.dump(diagnostic, f, indent=2, cls=NumpyEncoder)

    # ─── Step 7: Explainability ──────────────────────────────────
    print("\n▶ Step 7/8: Explainability analysis...")

    # Build results dict compatible with existing explainability module
    results = {
        "XGBoost_Judge": {
            "model": pipeline.xgb_judge,
            "metrics": pipeline.stage3_metrics,
            "cv": None,
        },
    }

    # Also add RF for comparison
    if pipeline.rf_final is not None:
        results["RandomForest_Stage1"] = {
            "model": pipeline.rf_final,
            "metrics": {"val_r2": pipeline.stage1_metrics.get("rf_oof_r2", 0)},
            "cv": None,
        }

    try:
        explain_results = run_explainability(results, eng_splits, feature_info,
                                              output_dir=args.output)
    except Exception as e:
        print(f"  [WARN] Explainability analysis failed: {e}")
        explain_results = {}

    # ─── Step 8: Material Ranking ─────────────────────────────────
    print("\n▶ Step 8/8: Ranking materials...")

    # Use the stacking pipeline for predictions in ranking
    # We need to provide a compatible results dict
    ranking_results = {
        "XGBoost_Judge": {
            "model": pipeline,  # StackingPipeline has predict()
            "metrics": pipeline.stage3_metrics,
            "cv": None,
        }
    }

    try:
        ranking, scores, stats = rank_materials(
            ranking_results, eng_splits, feature_info,
            output_dir=args.output,
        )
    except Exception as e:
        print(f"  [WARN] Ranking failed: {e}")
        print(f"  This may be due to interface changes — will fix in next iteration")
        ranking = None
        stats = {
            "total_materials": dataset_info["total_samples"],
            "score_max": 0,
            "top10_avg_tc": 0,
        }

    # ─── Export Dashboard Data ────────────────────────────────────
    if ranking is not None:
        try:
            export_dashboard_data(pipeline, eval_data, explain_results, ranking,
                                  stats, output_dir="dashboard/data")
        except Exception as e:
            print(f"  [WARN] Dashboard export failed: {e}")

    # ─── Pipeline Complete ────────────────────────────────────────
    elapsed = time.time() - start_time

    print("\n" + "╔" + "═" * 68 + "╗")
    print("║  STACKING PIPELINE COMPLETE                                     ║")
    print(f"║  Total time: {elapsed:.1f}s" + " " * max(0, 53 - len(f"{elapsed:.1f}")) + "║")
    print(f"║  Materials screened: {dataset_info['total_samples']}" + " " * max(0, 46 - len(str(dataset_info['total_samples']))) + "║")
    print(f"║  Architecture: RF + NN → XGBoost Judge                         ║")
    print(f"║  Stage 1 RF OOF R²:  {pipeline.stage1_metrics.get('rf_oof_r2', 0):.4f}" + " " * 42 + "║")
    if not skip_nn:
        print(f"║  Stage 1 NN OOF R²:  {pipeline.stage1_metrics.get('nn_oof_r2', 0):.4f}" + " " * 42 + "║")
    print(f"║  Stage 3 Val R²:     {pipeline.stage3_metrics.get('val_r2', 0):.4f}" + " " * 42 + "║")
    print(f"║  Test R²:            {test_metrics['test_r2']:.4f}" + " " * 42 + "║")
    print(f"║  Leakage risk:       {diagnostic['leakage_risk']}" + " " * max(0, 44 - len(diagnostic['leakage_risk'])) + "║")
    print("╚" + "═" * 68 + "╝")

    # Save full summary
    summary = {
        "pipeline_version": "3.0-stacking",
        "architecture": "RF + NN → XGBoost Judge",
        "elapsed_seconds": elapsed,
        "total_materials": dataset_info["total_samples"],
        "feature_counts": {
            "original": feature_info["original_count"],
            "matminer": feature_info.get("matminer_count", 0),
            "engineered": feature_info["engineered_count"],
            "total_input": feature_info["total_count"],
            "meta_matrix": pipeline.stage3_metrics.get("meta_matrix_dim", 0),
        },
        "stage1_rf_oof_r2": pipeline.stage1_metrics.get("rf_oof_r2", 0),
        "stage1_nn_oof_r2": pipeline.stage1_metrics.get("nn_oof_r2", 0),
        "stage3_val_r2": pipeline.stage3_metrics.get("val_r2", 0),
        "test_r2": test_metrics["test_r2"],
        "test_mae": test_metrics["test_mae"],
        "test_rmse": test_metrics["test_rmse"],
        "leakage_diagnostic": diagnostic,
    }

    with open(os.path.join(args.output, "training_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, cls=NumpyEncoder)

    print(f"\n[DONE] All results saved to {args.output}/")


if __name__ == "__main__":
    main()
