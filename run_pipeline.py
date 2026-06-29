"""
Transmon Qubit Materials Screening — Main Pipeline
===================================================
Run the entire ML pipeline end-to-end:
  1. Load UCI Superconductivity Dataset (21,263 materials)
  2. Engineer physics-informed features (4 loss channels)
  3. Train 3 models (Random Forest, XGBoost, Neural Network)
  4. Evaluate on held-out test set
  5. SHAP explainability analysis
  6. Rank materials by Qubit Suitability Score
  7. Generate publication-quality figures
  8. Export results for web dashboard

Usage:
    python run_pipeline.py              # Full pipeline
    python run_pipeline.py --quick      # Skip CV (faster)
    python run_pipeline.py --no-nn      # Skip neural network (fastest)

Google Colab:
    !pip install -r requirements.txt
    !python run_pipeline.py
"""

import os
import sys
import json
import time
import argparse

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_loader import load_and_prepare
from src.feature_engineering import engineer_splits
from src.train import train_all_models
from src.evaluate import evaluate_on_test, generate_comparison_table
from src.explainability import run_explainability
from src.rank_materials import rank_materials
from src.visualize import generate_all_plots


def export_dashboard_data(results, eval_data, explain_results, ranking, stats, output_dir="dashboard/data"):
    """Export all results as JSON for the web dashboard."""
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Model metrics
    model_metrics = {}
    for name, r in results.items():
        m = r["metrics"]
        cv = r.get("cv", {})
        tm = eval_data["test_metrics"].get(name, {})
        model_metrics[name] = {
            "val_r2": m["val_r2"],
            "val_mae": m["val_mae"],
            "val_rmse": m["val_rmse"],
            "test_r2": tm.get("test_r2", 0),
            "test_mae": tm.get("test_mae", 0),
            "test_rmse": tm.get("test_rmse", 0),
            "train_time": m["train_time_sec"],
            "cv_r2_mean": cv.get("r2_mean") if cv else None,
            "cv_r2_std": cv.get("r2_std") if cv else None,
        }
    
    with open(os.path.join(output_dir, "model_metrics.json"), "w") as f:
        json.dump(model_metrics, f, indent=2)
    
    # 2. Feature importance
    feat_imp = explain_results.get("feature_importance", {})
    # Strip non-serializable data
    clean_feat = {}
    for name, data in feat_imp.items():
        clean_feat[name] = {
            "features": data["features"],
            "importances": data["importances"],
        }
    with open(os.path.join(output_dir, "feature_importance.json"), "w") as f:
        json.dump(clean_feat, f, indent=2)
    
    # 3. Channel importance
    with open(os.path.join(output_dir, "channel_importance.json"), "w") as f:
        json.dump(explain_results.get("channel_importance", {}), f, indent=2)
    
    # 4. Top 50 candidates
    top50 = ranking.head(50)
    candidates = []
    for _, row in top50.iterrows():
        c = {"rank": int(row["rank"]), "predicted_Tc_K": round(float(row["predicted_Tc_K"]), 1),
             "actual_Tc_K": round(float(row["actual_Tc_K"]), 1),
             "qubit_suitability_score": round(float(row["qubit_suitability_score"]), 4)}
        for col in row.index:
            if col.endswith("_score") and col != "qubit_suitability_score":
                c[col] = round(float(row[col]), 4)
        candidates.append(c)
    
    with open(os.path.join(output_dir, "top_candidates.json"), "w") as f:
        json.dump(candidates, f, indent=2)
    
    # 5. Summary stats
    summary = {
        "total_materials": stats["total_materials"],
        "best_model": eval_data["best_model"],
        "best_r2": eval_data["test_metrics"][eval_data["best_model"]]["test_r2"],
        "top_score": stats["score_max"],
        "top10_avg_tc": stats["top10_avg_tc"],
    }
    with open(os.path.join(output_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    
    # 6. Predictions for scatter plot
    preds = {"actual": eval_data["actual"].tolist()}
    for name, pred in eval_data["predictions"].items():
        preds[name] = pred.tolist()
    with open(os.path.join(output_dir, "predictions.json"), "w") as f:
        json.dump(preds, f, indent=2)
    
    print(f"\n[EXPORT] Dashboard data saved to {output_dir}/")


def main():
    parser = argparse.ArgumentParser(description="Transmon Qubit Materials Screening Pipeline")
    parser.add_argument("--quick", action="store_true", help="Skip cross-validation (faster)")
    parser.add_argument("--no-nn", action="store_true", help="Skip neural network (fastest)")
    parser.add_argument("--output", default="results", help="Output directory")
    args = parser.parse_args()
    
    start_time = time.time()
    
    print("\n" + "╔" + "═" * 68 + "╗")
    print("║  TRANSMON QUBIT MATERIALS SCREENING — ML PIPELINE               ║")
    print("║  Engineering Quantum Coherence via Data-Driven Material Design   ║")
    print("╚" + "═" * 68 + "╝")
    
    # ─── Step 1: Data Loading ─────────────────────────────────────
    splits, feature_names, dataset_info = load_and_prepare()
    
    # ─── Step 2: Feature Engineering ──────────────────────────────
    eng_splits, scaler, feature_info = engineer_splits(splits)
    
    # ─── Step 3: Model Training ───────────────────────────────────
    results = train_all_models(eng_splits, feature_info, output_dir=args.output, run_cv=not args.quick)
    
    # Remove NN if requested
    if args.no_nn and "NeuralNetwork" in results:
        del results["NeuralNetwork"]
    
    # ─── Step 4: Test Evaluation ──────────────────────────────────
    eval_data = evaluate_on_test(results, eng_splits, output_dir=args.output)
    comparison_table = generate_comparison_table(results, eval_data, output_dir=args.output)
    
    # ─── Step 5: Explainability ───────────────────────────────────
    explain_results = run_explainability(results, eng_splits, feature_info, output_dir=args.output)
    
    # ─── Step 6: Material Ranking ─────────────────────────────────
    ranking, scores, stats = rank_materials(results, eng_splits, feature_info, output_dir=args.output)
    
    # ─── Step 7: Visualization ────────────────────────────────────
    generate_all_plots(results, eval_data, explain_results, ranking, output_dir=os.path.join(args.output, "plots"))
    
    # ─── Step 8: Dashboard Export ─────────────────────────────────
    export_dashboard_data(results, eval_data, explain_results, ranking, stats, output_dir="dashboard/data")
    
    elapsed = time.time() - start_time
    
    print("\n" + "╔" + "═" * 68 + "╗")
    print("║  PIPELINE COMPLETE                                              ║")
    print(f"║  Total time: {elapsed:.1f}s" + " " * (53 - len(f"{elapsed:.1f}")) + "║")
    print(f"║  Materials screened: {stats['total_materials']}" + " " * (46 - len(str(stats['total_materials']))) + "║")
    print(f"║  Best model: {eval_data['best_model']} (R² = {eval_data['test_metrics'][eval_data['best_model']]['test_r2']:.4f})" + " " * 20 + "║")
    print("╚" + "═" * 68 + "╝")


if __name__ == "__main__":
    main()
