"""
Explainability Module — Version 2 (Research-Grade)
====================================================
Comprehensive model interpretability:
  - SHAP analysis (TreeExplainer + KernelExplainer)
  - SHAP beeswarm and interaction plots
  - Permutation importance (model-agnostic)
  - Partial Dependence Plots (PDP)
  - Loss channel mapping for transmon decoherence analysis
"""

import os
import numpy as np
import pandas as pd
import shap
import json
from sklearn.inspection import permutation_importance, partial_dependence


def compute_shap_values(model, X_sample, model_name, max_samples=500):
    """Compute SHAP values for a model."""
    print(f"\n  Computing SHAP values for {model_name}...")

    # Sample for speed
    if len(X_sample) > max_samples:
        X_shap = X_sample.sample(n=max_samples, random_state=42)
    else:
        X_shap = X_sample

    if model_name == "NeuralNetwork":
        # Use gradient explainer for NN
        import torch

        def predict_fn(x):
            model.model.eval()
            t = torch.FloatTensor(x).to(model.device)
            with torch.no_grad():
                return model.model(t).squeeze().cpu().numpy()

        background = X_shap.iloc[:100]
        explainer = shap.KernelExplainer(predict_fn, background)
        shap_values = explainer.shap_values(X_shap.iloc[:200])
    elif model_name == "StackingEnsemble":
        # Skip SHAP for stacking (complex multi-model structure)
        print(f"    Skipping SHAP for StackingEnsemble (uses meta-learner weights instead)")
        return None, X_shap
    elif model_name == "CatBoost":
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_shap)
    else:  # RandomForest, XGBoost, LightGBM, ExtraTrees
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_shap)

    print(f"    SHAP values computed: shape={np.array(shap_values).shape}")
    return shap_values, X_shap


def get_feature_importance(results, feature_names, top_n=20):
    """Extract and rank feature importance from all models."""
    importance_data = {}

    for name, r in results.items():
        model = r["model"]

        if hasattr(model, "feature_importances_") and model.feature_importances_ is not None:
            imp = model.feature_importances_
        else:
            imp = np.zeros(len(feature_names))

        # Handle dimension mismatch
        if len(imp) != len(feature_names):
            print(f"  [WARN] Feature importance size mismatch for {name}: "
                  f"{len(imp)} vs {len(feature_names)}")
            imp = np.zeros(len(feature_names))

        # Normalize
        imp = imp / (imp.sum() + 1e-10)

        # Sort
        indices = np.argsort(imp)[::-1]
        importance_data[name] = {
            "features": [feature_names[i] for i in indices[:top_n]],
            "importances": [float(imp[i]) for i in indices[:top_n]],
            "all_importances": {feature_names[i]: float(imp[i]) for i in range(len(feature_names))},
        }

    return importance_data


def compute_permutation_importance(results, splits, top_n=20, n_repeats=10):
    """
    Model-agnostic permutation importance for all models.
    Measures how much performance drops when each feature is shuffled.
    """
    print("\n  Computing permutation importance...")

    X_test, y_test = splits["test"]
    y_test_flat = y_test.values.ravel() if hasattr(y_test, "values") else y_test.ravel()
    feature_names = list(X_test.columns)

    perm_data = {}

    for name, r in results.items():
        if name in ["NeuralNetwork", "StackingEnsemble"]:
            # Skip slow models for permutation importance
            print(f"    Skipping permutation importance for {name} (too slow)")
            continue

        print(f"    {name}...")
        model = r["model"]
        perm_result = permutation_importance(
            model, X_test, y_test_flat,
            n_repeats=n_repeats,
            random_state=42,
            scoring="r2",
            n_jobs=-1,
        )

        # Sort by importance
        indices = np.argsort(perm_result.importances_mean)[::-1]
        perm_data[name] = {
            "features": [feature_names[i] for i in indices[:top_n]],
            "importances_mean": [float(perm_result.importances_mean[i]) for i in indices[:top_n]],
            "importances_std": [float(perm_result.importances_std[i]) for i in indices[:top_n]],
        }

    return perm_data


def compute_partial_dependence_data(results, X_test, feature_names, top_n=5):
    """
    Compute Partial Dependence for top features.
    Shows the marginal effect of a feature on predictions.
    """
    print("\n  Computing Partial Dependence Plots data...")

    pd_data = {}

    # Use best tree-based model for PDP
    best_model_name = None
    for name in ["XGBoost", "LightGBM", "RandomForest"]:
        if name in results:
            best_model_name = name
            break

    if best_model_name is None:
        return pd_data

    model = results[best_model_name]["model"]

    # Get top features from feature importance
    if hasattr(model, "feature_importances_") and model.feature_importances_ is not None:
        imp = model.feature_importances_
        top_indices = np.argsort(imp)[::-1][:top_n]
    else:
        top_indices = list(range(top_n))

    print(f"    Using {best_model_name} for PDP")

    for idx in top_indices:
        feat_name = feature_names[idx]
        print(f"    PDP for: {feat_name}")

        try:
            pdp_result = partial_dependence(
                model, X_test, features=[idx],
                kind="average", grid_resolution=50,
            )

            pd_data[feat_name] = {
                "grid_values": pdp_result["grid_values"][0].tolist(),
                "avg_predictions": pdp_result["average"][0].tolist(),
            }
        except Exception as e:
            print(f"      Error: {e}")

    pd_data["_model_used"] = best_model_name
    return pd_data


def map_to_loss_channels(importance_data, feature_info):
    """Map feature importances to transmon decoherence loss channels."""
    channel_mapping = feature_info.get("channel_mapping", {})

    channel_importance = {}

    for model_name, imp_data in importance_data.items():
        all_imp = imp_data["all_importances"]
        channels = {}

        for channel_name, channel_features in channel_mapping.items():
            channel_imp = sum(all_imp.get(f, 0) for f in channel_features)
            channels[channel_name] = float(channel_imp)

        # Add "base_features" for non-engineered features
        engineered_set = set()
        for feats in channel_mapping.values():
            engineered_set.update(feats)

        base_imp = sum(v for k, v in all_imp.items() if k not in engineered_set)
        channels["base_material_properties"] = float(base_imp)

        channel_importance[model_name] = channels

    return channel_importance


def run_explainability(results, splits, feature_info, output_dir="results"):
    """Full explainability pipeline (V2 — research-grade)."""
    print("\n" + "=" * 70)
    print("  EXPLAINABILITY ANALYSIS (V2 — RESEARCH-GRADE)")
    print("=" * 70)

    os.makedirs(os.path.join(output_dir, "shap"), exist_ok=True)

    X_test, _ = splits["test"]
    feature_names = list(X_test.columns)

    # 1. Feature importance (built-in)
    importance_data = get_feature_importance(results, feature_names)

    # 2. SHAP values (for tree-based models)
    shap_data = {}
    for name in ["RandomForest", "XGBoost", "LightGBM", "CatBoost", "ExtraTrees"]:
        if name in results:
            sv, x_shap = compute_shap_values(results[name]["model"], X_test, name)
            if sv is not None:
                shap_data[name] = {"shap_values": sv, "X_shap": x_shap}

    # 3. Permutation importance (model-agnostic)
    perm_data = compute_permutation_importance(results, splits)

    # 4. Partial Dependence
    pd_data = compute_partial_dependence_data(results, X_test, feature_names)

    # 5. Map to loss channels
    channel_importance = map_to_loss_channels(importance_data, feature_info)

    # Print top features per model
    for name, imp in importance_data.items():
        print(f"\n  Top 10 features — {name}:")
        for i, (feat, imp_val) in enumerate(zip(imp["features"][:10], imp["importances"][:10])):
            bar = "█" * int(imp_val * 200)
            print(f"    {i+1:2d}. {feat:<35s} {imp_val:.4f} {bar}")

    # Print channel mapping
    print(f"\n  Loss Channel Importance Mapping:")
    for name, channels in channel_importance.items():
        print(f"\n    {name}:")
        for ch, imp_val in sorted(channels.items(), key=lambda x: -x[1]):
            print(f"      {ch:<30s}: {imp_val:.4f}")

    # Save results
    explain_results = {
        "feature_importance": importance_data,
        "channel_importance": channel_importance,
        "permutation_importance": perm_data,
        "partial_dependence": {k: v for k, v in pd_data.items() if not k.startswith("_")},
    }

    explain_path = os.path.join(output_dir, "explainability.json")
    with open(explain_path, "w") as f:
        json.dump(explain_results, f, indent=2, default=str)

    # Add non-serializable data for plot generation
    explain_results["shap_data"] = shap_data
    explain_results["partial_dependence_full"] = pd_data

    print(f"\n[DONE] Explainability analysis saved to {explain_path}")
    print("=" * 70)

    return explain_results
