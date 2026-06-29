"""
Material Ranking Module
=======================
Ranks all materials by Qubit Suitability Score and cross-references
with known transmon materials (Al, Nb, NbN, Ta, TiN).
"""

import os
import json
import numpy as np
import pandas as pd


# Known qubit-relevant materials and their typical formulas in the dataset
KNOWN_QUBIT_MATERIALS = {
    "Nb": {"role": "Junction + resonator metal", "status": "Industry standard (IBM, Google)"},
    "Al": {"role": "Junction barrier (AlOx)", "status": "Universal junction material"},
    "Ta": {"role": "Capacitor metal", "status": "Emerging — 1ms T1 achieved (2025)"},
    "NbN": {"role": "Crystalline junction candidate", "status": "Frontier research (Planaron)"},
    "TiN": {"role": "Resonator material", "status": "Used in NIST/Google designs"},
    "NbTi": {"role": "Superconducting wiring", "status": "Cryogenic cable standard"},
    "MgB2": {"role": "High-Tc candidate", "status": "Research — operates at higher T"},
    "V3Si": {"role": "A15 superconductor", "status": "Research candidate"},
}


def compute_qubit_suitability_score(X_eng, y_pred, feature_info):
    """
    Compute composite Qubit Suitability Score for each material.
    
    Score combines:
    - ML-predicted Tc (superconductivity feasibility)
    - Physics-informed coherence features (loss channel proxies)
    
    Weights follow loss channel contributions:
        SM (45%) + MA (10%) → oxide_formation_tendency (inverted)
        JTB (30%) → crystallinity_score
        SA (15%) → surface_stability_score
    """
    scores = pd.DataFrame(index=X_eng.index)
    
    # 1. Tc component — normalized predicted critical temperature
    tc_norm = (y_pred - y_pred.min()) / (y_pred.max() - y_pred.min() + 1e-10)
    scores["tc_score"] = tc_norm
    
    # 2. Coherence components from engineered features
    eng_features = feature_info.get("engineered_features", [])
    
    if "oxide_formation_tendency" in X_eng.columns:
        # Lower oxide = better (invert)
        oxide = X_eng["oxide_formation_tendency"].values
        oxide_norm = (oxide - oxide.min()) / (oxide.max() - oxide.min() + 1e-10)
        scores["sm_ma_score"] = 1.0 - oxide_norm  # Inverted
    
    if "crystallinity_score" in X_eng.columns:
        cryst = X_eng["crystallinity_score"].values
        cryst_norm = (cryst - cryst.min()) / (cryst.max() - cryst.min() + 1e-10)
        scores["jtb_score"] = cryst_norm
    
    if "surface_stability_score" in X_eng.columns:
        surf = X_eng["surface_stability_score"].values
        surf_norm = (surf - surf.min()) / (surf.max() - surf.min() + 1e-10)
        scores["sa_score"] = surf_norm
    
    if "dielectric_loss_proxy" in X_eng.columns:
        diel = X_eng["dielectric_loss_proxy"].values
        diel_norm = (diel - diel.min()) / (diel.max() - diel.min() + 1e-10)
        scores["tls_score"] = 1.0 - diel_norm  # Lower loss = better
    
    if "cryogenic_compatibility" in X_eng.columns:
        cryo = X_eng["cryogenic_compatibility"].values
        cryo_norm = (cryo - cryo.min()) / (cryo.max() - cryo.min() + 1e-10)
        scores["cryo_score"] = cryo_norm
    
    # 3. Composite weighted score
    # Weights: Tc feasibility (20%) + SM/MA (30%) + JTB (20%) + SA (10%) + TLS (10%) + Cryo (10%)
    composite = np.zeros(len(scores))
    weight_sum = 0.0
    
    weight_map = {
        "tc_score": 0.20,
        "sm_ma_score": 0.30,
        "jtb_score": 0.20,
        "sa_score": 0.10,
        "tls_score": 0.10,
        "cryo_score": 0.10,
    }
    
    for col, w in weight_map.items():
        if col in scores.columns:
            composite += w * scores[col].values
            weight_sum += w
    
    scores["qubit_suitability_score"] = composite / (weight_sum + 1e-10)
    
    return scores


def rank_materials(results, splits, feature_info, output_dir="results"):
    """Rank all materials using the best model's predictions."""
    print("\n" + "=" * 70)
    print("  MATERIAL RANKING — QUBIT SUITABILITY SCORING")
    print("=" * 70)
    
    os.makedirs(os.path.join(output_dir, "rankings"), exist_ok=True)
    
    # Use best model (XGBoost typically)
    best_model_name = max(results, key=lambda k: results[k]["metrics"]["val_r2"])
    best_model = results[best_model_name]["model"]
    print(f"\n  Using best model: {best_model_name}")
    
    # Predict on full dataset (all splits combined)
    all_X = pd.concat([splits["train"][0], splits["val"][0], splits["test"][0]], axis=0).reset_index(drop=True)
    all_y = pd.concat([splits["train"][1], splits["val"][1], splits["test"][1]], axis=0).reset_index(drop=True)
    
    y_pred = best_model.predict(all_X)
    y_actual = all_y.values.ravel()
    
    # Compute suitability scores
    scores = compute_qubit_suitability_score(all_X, y_pred, feature_info)
    
    # Build ranking table
    ranking = scores.copy()
    ranking["predicted_Tc_K"] = y_pred
    ranking["actual_Tc_K"] = y_actual
    ranking["material_index"] = range(len(ranking))
    
    # Sort by suitability
    ranking = ranking.sort_values("qubit_suitability_score", ascending=False).reset_index(drop=True)
    ranking["rank"] = range(1, len(ranking) + 1)
    
    # Top 50
    top50 = ranking.head(50)
    print(f"\n  TOP 20 CANDIDATE MATERIALS:")
    print(f"  {'Rank':<6} {'Score':<8} {'Pred Tc':<10} {'Actual Tc':<10} {'SM/MA':<8} {'JTB':<8} {'SA':<8}")
    print(f"  {'─'*60}")
    for _, row in top50.head(20).iterrows():
        sm = f"{row.get('sm_ma_score', 0):.3f}"
        jtb = f"{row.get('jtb_score', 0):.3f}"
        sa = f"{row.get('sa_score', 0):.3f}"
        print(f"  {int(row['rank']):<6} {row['qubit_suitability_score']:.4f}  "
              f"{row['predicted_Tc_K']:>8.1f}K  {row['actual_Tc_K']:>8.1f}K  "
              f"{sm:<8} {jtb:<8} {sa:<8}")
    
    # Save rankings
    top50_path = os.path.join(output_dir, "rankings", "top50_candidates.csv")
    top50.to_csv(top50_path, index=False)
    
    full_path = os.path.join(output_dir, "rankings", "full_ranking.csv")
    ranking.to_csv(full_path, index=False)
    
    # Score distribution stats
    stats = {
        "total_materials": len(ranking),
        "best_model": best_model_name,
        "score_mean": float(ranking["qubit_suitability_score"].mean()),
        "score_std": float(ranking["qubit_suitability_score"].std()),
        "score_max": float(ranking["qubit_suitability_score"].max()),
        "score_min": float(ranking["qubit_suitability_score"].min()),
        "top10_avg_tc": float(ranking.head(10)["predicted_Tc_K"].mean()),
        "top10_avg_score": float(ranking.head(10)["qubit_suitability_score"].mean()),
    }
    
    stats_path = os.path.join(output_dir, "rankings", "ranking_stats.json")
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    
    print(f"\n  Ranking Statistics:")
    print(f"    Mean score:  {stats['score_mean']:.4f}")
    print(f"    Std score:   {stats['score_std']:.4f}")
    print(f"    Top 10 avg Tc: {stats['top10_avg_tc']:.1f} K")
    
    print(f"\n[DONE] Rankings saved:")
    print(f"  Top 50: {top50_path}")
    print(f"  Full:   {full_path}")
    print("=" * 70)
    
    return ranking, scores, stats
