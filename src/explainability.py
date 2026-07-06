"""
Explainability Module
=====================
SHAP analysis and feature importance for all models.
Maps feature importance back to transmon decoherence loss channels.
"""

import os
import numpy as np
import pandas as pd
import shap
import json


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
    elif model_name == "XGBoost":
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_shap)
    else:  # RandomForest
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_shap)
    
    print(f"    SHAP values computed: shape={np.array(shap_values).shape}")
    return shap_values, X_shap


def get_feature_importance(results, feature_names, top_n=20):
    """Extract and rank feature importance from all models."""
    importance_data = {}
    
    for name, r in results.items():
        model = r["model"]
        
        if hasattr(model, "feature_importances_"):
            imp = model.feature_importances_
        elif name == "NeuralNetwork" and model.feature_importances_ is not None:
            imp = model.feature_importances_
        else:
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
    """Full explainability pipeline."""
    print("\n" + "=" * 70)
    print("  EXPLAINABILITY ANALYSIS")
    print("=" * 70)
    
    os.makedirs(os.path.join(output_dir, "shap"), exist_ok=True)
    
    X_test, _ = splits["test"]
    feature_names = list(X_test.columns)
    
    # Feature importance
    importance_data = get_feature_importance(results, feature_names)
    
    # SHAP values (for tree-based models — faster)
    shap_data = {}
    for name in ["RandomForest", "XGBoost"]:
        if name in results:
            sv, x_shap = compute_shap_values(results[name]["model"], X_test, name)
            shap_data[name] = {"shap_values": sv, "X_shap": x_shap}
    
    # Map to loss channels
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
    }
    
    explain_path = os.path.join(output_dir, "explainability.json")
    with open(explain_path, "w") as f:
        json.dump(explain_results, f, indent=2, default=str)
    
    explain_results["shap_data"] = shap_data
    
    print(f"\n[DONE] Explainability analysis saved to {explain_path}")
    print("=" * 70)
    
    return explain_results
