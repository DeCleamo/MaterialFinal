"""
Ablation Study Module
======================
Systematic experiments to show the contribution of each pipeline component.

Experiments:
  1. RF alone (no stacking)           — baseline
  2. XGBoost alone (no stacking)      — baseline
  3. NN alone (no stacking)           — baseline
  4. Stacking (33 features, XGB)      — the B1 fix
  5. Stacking (33 features, Ridge)    — simpler meta-learner
  6. Without physics features         — do engineered features help Tc?
  7. Ranking with vs without physics  — do physics features change ranking?
"""

import time
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

from src.models import create_random_forest, create_xgboost, NeuralNetWrapper
from src.stacking import StackingPipeline


def _evaluate(y_true, y_pred):
    """Compute standard regression metrics."""
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
    }


def run_ablation(eng_splits, feature_info, nn_epochs=300, skip_nn=False):
    """
    Run the full ablation study.

    Args:
        eng_splits: dict with "train", "val", "test" splits (engineered features)
        feature_info: dict from feature engineering
        nn_epochs: max NN epochs (default: 300)
        skip_nn: if True, skip NN-dependent experiments

    Returns:
        dict: ablation results for all experiments
    """
    print("\n" + "═" * 70)
    print("  ABLATION STUDY — Component Contribution Analysis")
    print("═" * 70)

    X_train, y_train = eng_splits["train"]
    X_val, y_val = eng_splits["val"]
    X_test, y_test = eng_splits["test"]

    X_train_arr = X_train.values if hasattr(X_train, "values") else np.array(X_train)
    y_train_arr = y_train.values.ravel() if hasattr(y_train, "values") else np.ravel(y_train)
    X_val_arr = X_val.values if hasattr(X_val, "values") else np.array(X_val)
    y_val_arr = y_val.values.ravel() if hasattr(y_val, "values") else np.ravel(y_val)
    X_test_arr = X_test.values if hasattr(X_test, "values") else np.array(X_test)
    y_test_arr = y_test.values.ravel() if hasattr(y_test, "values") else np.ravel(y_test)

    n_features = X_train_arr.shape[1]
    results = {}

    # ── Experiment 1: RF Alone ────────────────────────────────────
    print("\n  [1/7] Random Forest alone...")
    t0 = time.time()
    rf = create_random_forest(n_features=n_features)
    rf.fit(X_train_arr, y_train_arr)
    rf_pred = rf.predict(X_test_arr)
    results["RF_alone"] = {
        **_evaluate(y_test_arr, rf_pred),
        "time_sec": time.time() - t0,
        "description": "Random Forest — no stacking",
    }
    print(f"      R² = {results['RF_alone']['r2']:.4f}  MAE = {results['RF_alone']['mae']:.2f}K")

    # ── Experiment 2: XGBoost Alone ───────────────────────────────
    print("\n  [2/7] XGBoost alone...")
    t0 = time.time()
    xgb = create_xgboost(n_features=n_features)
    xgb.fit(X_train_arr, y_train_arr)
    xgb_pred = xgb.predict(X_test_arr)
    results["XGB_alone"] = {
        **_evaluate(y_test_arr, xgb_pred),
        "time_sec": time.time() - t0,
        "description": "XGBoost — no stacking",
    }
    print(f"      R² = {results['XGB_alone']['r2']:.4f}  MAE = {results['XGB_alone']['mae']:.2f}K")

    # ── Experiment 3: NN Alone ────────────────────────────────────
    if not skip_nn:
        print("\n  [3/7] Neural Network alone...")
        t0 = time.time()
        nn = NeuralNetWrapper(input_dim=n_features, embedding_dim=32,
                              epochs=nn_epochs, batch_size=256)
        nn.fit(X_train_arr, y_train_arr, X_val=X_val_arr, y_val=y_val_arr)
        nn_pred = nn.predict(X_test_arr)
        results["NN_alone"] = {
            **_evaluate(y_test_arr, nn_pred),
            "time_sec": time.time() - t0,
            "description": "Neural Network — no stacking",
        }
        print(f"      R² = {results['NN_alone']['r2']:.4f}  MAE = {results['NN_alone']['mae']:.2f}K")
    else:
        print("\n  [3/7] Neural Network alone — SKIPPED (--no-nn)")

    # ── Experiment 4: Stacking (33 features, XGB Judge) ───────────
    print("\n  [4/7] Stacking (33 features, XGBoost Judge)...")
    t0 = time.time()
    stack_xgb = StackingPipeline(n_splits=5, embedding_dim=32,
                                  nn_epochs=nn_epochs, skip_nn=skip_nn)
    stack_xgb.fit(X_train, y_train, X_val, y_val)
    stack_xgb_pred = stack_xgb.predict(X_test, judge="xgb")
    results["Stacking_XGB_33"] = {
        **_evaluate(y_test_arr, stack_xgb_pred),
        "time_sec": time.time() - t0,
        "meta_features": stack_xgb.stage2_metrics.get("meta_matrix_dim", 33),
        "description": "Stacking (fixed 33-feature meta-matrix, XGB judge)",
    }
    print(f"      R² = {results['Stacking_XGB_33']['r2']:.4f}  MAE = {results['Stacking_XGB_33']['mae']:.2f}K")

    # ── Experiment 5: Stacking (33 features, Ridge Judge) ─────────
    print("\n  [5/7] Stacking (33 features, Ridge Judge)...")
    # Reuse the same pipeline, just predict with Ridge
    stack_ridge_pred = stack_xgb.predict(X_test, judge="ridge")
    results["Stacking_Ridge_33"] = {
        **_evaluate(y_test_arr, stack_ridge_pred),
        "time_sec": results["Stacking_XGB_33"]["time_sec"],  # Same pipeline
        "meta_features": stack_xgb.stage2_metrics.get("meta_matrix_dim", 33),
        "ridge_alpha": stack_xgb.stage2_metrics.get("ridge_alpha", None),
        "description": "Stacking (fixed 33-feature meta-matrix, Ridge judge)",
    }
    print(f"      R² = {results['Stacking_Ridge_33']['r2']:.4f}  MAE = {results['Stacking_Ridge_33']['mae']:.2f}K")

    # ── Experiment 6: Without Physics Features ────────────────────
    print("\n  [6/7] RF without physics features...")
    original_features = feature_info.get("original_features", [])
    if original_features:
        # Filter to only original UCI features (no engineered)
        orig_cols = [c for c in original_features if c in X_train.columns]
        X_train_orig = X_train[orig_cols].values
        X_test_orig = X_test[orig_cols].values

        t0 = time.time()
        rf_no_phys = create_random_forest(n_features=len(orig_cols))
        rf_no_phys.fit(X_train_orig, y_train_arr)
        rf_no_phys_pred = rf_no_phys.predict(X_test_orig)
        results["RF_no_physics"] = {
            **_evaluate(y_test_arr, rf_no_phys_pred),
            "time_sec": time.time() - t0,
            "n_features": len(orig_cols),
            "description": "RF with original UCI features only (no physics engineering)",
        }
        print(f"      R² = {results['RF_no_physics']['r2']:.4f}  MAE = {results['RF_no_physics']['mae']:.2f}K"
              f"  ({len(orig_cols)} features)")
    else:
        print("      [SKIP] Could not identify original features")

    # ── Experiment 7: Ranking With vs Without Physics ─────────────
    print("\n  [7/7] Ranking comparison (with vs without physics features)...")
    # This is a qualitative comparison — we just report whether rankings differ
    if original_features and "RF_no_physics" in results:
        # Get top 10 material indices from each
        from src.rank_materials import compute_qubit_suitability_score

        # With physics features
        all_X = pd.concat([X_train, X_val, X_test], axis=0).reset_index(drop=True)
        all_y = pd.concat([y_train, y_val, y_test], axis=0).reset_index(drop=True)
        y_all_arr = all_y.values.ravel()

        # RF with physics → predict all
        rf_full = create_random_forest(n_features=n_features)
        rf_full.fit(X_train_arr, y_train_arr)
        pred_with = rf_full.predict(all_X.values)
        scores_with = compute_qubit_suitability_score(all_X, pred_with, feature_info)
        top10_with = scores_with.nlargest(10, "qubit_suitability_score").index.tolist()

        # RF without physics → predict all (scores will lack physics features)
        all_X_orig = all_X[orig_cols]
        pred_without = rf_no_phys.predict(all_X_orig.values)
        # Score without physics features (engineering features won't be in all_X_orig)
        empty_feature_info = {**feature_info, "engineered_features": []}
        scores_without = compute_qubit_suitability_score(all_X_orig, pred_without, empty_feature_info)
        top10_without = scores_without.nlargest(10, "qubit_suitability_score").index.tolist()

        overlap = len(set(top10_with) & set(top10_without))
        results["ranking_comparison"] = {
            "top10_overlap": overlap,
            "top10_with_physics": top10_with,
            "top10_without_physics": top10_without,
            "description": "How much the top-10 ranking changes with/without physics features",
        }
        print(f"      Top-10 overlap: {overlap}/10 materials are the same")
        if overlap < 7:
            print(f"      → Physics features SIGNIFICANTLY change the ranking")
        else:
            print(f"      → Physics features have MODEST impact on ranking")
    else:
        print("      [SKIP] Requires experiment 6")

    # ── Summary Table ─────────────────────────────────────────────
    print("\n" + "═" * 70)
    print("  ABLATION STUDY — SUMMARY")
    print("═" * 70)
    print(f"\n  {'Experiment':<28} {'R²':>8} {'MAE (K)':>10} {'RMSE (K)':>10} {'Time':>8}")
    print(f"  {'─'*66}")

    for name, r in results.items():
        if "r2" in r:
            time_str = f"{r['time_sec']:.1f}s" if "time_sec" in r else "—"
            marker = "★" if r["r2"] == max(
                rr["r2"] for rr in results.values() if "r2" in rr
            ) else " "
            print(f"  {marker} {name:<26} {r['r2']:>8.4f} {r['mae']:>10.2f} {r['rmse']:>10.2f} {time_str:>8}")

    print(f"  {'─'*66}")

    # Key insight
    rf_alone_r2 = results.get("RF_alone", {}).get("r2", 0)
    best_stack = max(
        results.get("Stacking_XGB_33", {}).get("r2", 0),
        results.get("Stacking_Ridge_33", {}).get("r2", 0),
    )
    if best_stack > rf_alone_r2:
        print(f"\n  ✓ Stacking improves over RF alone: {best_stack:.4f} vs {rf_alone_r2:.4f} (+{best_stack - rf_alone_r2:.4f})")
    else:
        print(f"\n  ✗ Stacking does NOT improve over RF alone: {best_stack:.4f} vs {rf_alone_r2:.4f}")

    rf_no_phys_r2 = results.get("RF_no_physics", {}).get("r2", 0)
    if rf_no_phys_r2 > 0:
        delta = rf_alone_r2 - rf_no_phys_r2
        if abs(delta) < 0.005:
            print(f"  ~ Physics features have MINIMAL impact on Tc prediction (Δ={delta:+.4f})")
        else:
            print(f"  {'✓' if delta > 0 else '✗'} Physics features {'help' if delta > 0 else 'hurt'} Tc prediction by {abs(delta):.4f}")

    ranking_cmp = results.get("ranking_comparison", {})
    if ranking_cmp:
        overlap = ranking_cmp.get("top10_overlap", 10)
        print(f"  {'✓' if overlap < 7 else '~'} Physics features change {10 - overlap}/10 top-ranked materials")

    print("\n" + "═" * 70)

    return results
