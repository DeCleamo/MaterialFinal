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


def rank_materials(results, splits, feature_info, formula_splits=None, output_dir="results"):
    """Rank all materials using the best model's predictions.
    
    Args:
        results: dict of model results {name: {"model": ..., "metrics": ...}}
        splits: dict of data splits {"train": (X, y), ...}
        feature_info: dict from feature engineering
        formula_splits: dict of formula Series per split, or None
        output_dir: where to save rankings
    """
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
    
    # Combine formulas if available
    all_formulas = None
    if formula_splits is not None:
        all_formulas = pd.concat(
            [formula_splits["train"], formula_splits["val"], formula_splits["test"]],
            axis=0
        ).reset_index(drop=True)
    
    # Compute suitability scores
    scores = compute_qubit_suitability_score(all_X, y_pred, feature_info)
    
    # Build ranking table
    ranking = scores.copy()
    ranking["predicted_Tc_K"] = y_pred
    ranking["actual_Tc_K"] = y_actual
    ranking["material_index"] = range(len(ranking))
    
    # Add chemical formulas
    if all_formulas is not None:
        ranking["formula"] = all_formulas.values
    
    # Sort by suitability
    ranking = ranking.sort_values("qubit_suitability_score", ascending=False).reset_index(drop=True)
    ranking["rank"] = range(1, len(ranking) + 1)
    
    # Reorder columns to put rank and formula (material name) first
    cols = ranking.columns.tolist()
    front_cols = ["rank"]
    if "formula" in cols:
        front_cols.append("formula")
    front_cols.extend(["qubit_suitability_score", "predicted_Tc_K", "actual_Tc_K"])
    remaining = [c for c in cols if c not in front_cols]
    ranking = ranking[front_cols + remaining]
    
    # Top 50
    top50 = ranking.head(50)
    print(f"\n  TOP 20 CANDIDATE MATERIALS:")
    if "formula" in top50.columns:
        print(f"  {'Rank':<6} {'Formula':<30} {'Score':<8} {'Pred Tc':<10} {'Actual Tc':<10}")
        print(f"  {'─'*70}")
        for _, row in top50.head(20).iterrows():
            formula = row.get('formula', f'Material #{int(row["material_index"])}')
            print(f"  {int(row['rank']):<6} {str(formula):<30} {row['qubit_suitability_score']:.4f}  "
                  f"{row['predicted_Tc_K']:>8.1f}K  {row['actual_Tc_K']:>8.1f}K")
    else:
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
    
    # ── Validate against known qubit materials ──
    if "formula" in ranking.columns:
        validate_known_materials(ranking)
    
    print("=" * 70)
    
    return ranking, scores, stats


def validate_known_materials(ranking):
    """
    Validate the ranking against known qubit-relevant materials.
    
    Searches for Nb, Al, Ta, TiN, V₃Si, Nb₃Sn in the ranking and reports
    their rank, score, and percentile. If Ta and Nb rank in the top 5-10%,
    the scoring formula is validated.
    """
    print(f"\n  ┌─── VALIDATION: KNOWN QUBIT MATERIALS ──────────┐")
    
    total = len(ranking)
    
    # Materials to search for with regex patterns and descriptions
    targets = [
        ("Nb (pure)",       r"^Nb1$",       "IBM/Google standard junction+resonator"),
        ("Al (pure)",       r"^Al1$",       "Universal junction barrier (AlOx)"),
        ("Ta (pure)",       r"^Ta1$",       "Emerging — 1ms T1 achieved (2025)"),
        ("TiN",             r"^Ti1N1$",     "NIST/Google resonator material"),
        ("Nb₃Sn",           r"^Nb3Sn",     "A15 superconductor"),
        ("V₃Si",            r"^V3Si",      "A15 superconductor candidate"),
    ]
    
    validation_results = []
    
    print(f"  │{'':50s}│")
    print(f"  │  {'Material':<12} {'Rank':>6} {'/ Total':>8} {'Pctile':>8} {'Score':>8} {'Tc(K)':>8}  │")
    print(f"  │  {'─'*46}  │")
    
    for name, pattern, role in targets:
        matches = ranking[ranking["formula"].str.contains(pattern, regex=True, na=False)]
        if len(matches) == 0:
            print(f"  │  {name:<12} {'NOT FOUND':>30}            │")
            validation_results.append({"material": name, "found": False})
            continue
        
        # Take the best-scoring match
        best = matches.iloc[0]  # Already sorted by score descending
        rank = int(best["rank"])
        percentile = (1 - rank / total) * 100
        score = best["qubit_suitability_score"]
        tc = best["predicted_Tc_K"]
        
        marker = "✓" if percentile >= 90 else "~" if percentile >= 70 else "✗"
        print(f"  │  {name:<12} {rank:>6} {f'/ {total}':>8} {percentile:>7.1f}% {score:>8.4f} {tc:>7.1f}  {marker} │")
        
        validation_results.append({
            "material": name,
            "found": True,
            "formula": best["formula"],
            "rank": rank,
            "percentile": percentile,
            "score": float(score),
            "predicted_tc": float(tc),
            "role": role,
        })
    
    print(f"  │{'':50s}│")
    
    # Summary verdict
    found = [v for v in validation_results if v.get("found")]
    top_10_pct = [v for v in found if v.get("percentile", 0) >= 90]
    
    if len(top_10_pct) >= 2:
        print(f"  │  ✓ VALIDATED: {len(top_10_pct)}/{len(found)} known materials    │")
        print(f"  │    rank in top 10% — scoring formula works!     │")
    elif len(top_10_pct) >= 1:
        print(f"  │  ~ PARTIAL: {len(top_10_pct)}/{len(found)} in top 10%            │")
        print(f"  │    Consider tuning scoring weights.              │")
    else:
        print(f"  │  ✗ NOT VALIDATED: 0/{len(found)} in top 10%          │")
        print(f"  │    Scoring weights need debugging.               │")
    
    print(f"  └────────────────────────────────────────────────┘")
    
    return validation_results
