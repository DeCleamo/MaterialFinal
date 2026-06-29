"""
Feature Engineering Module
===========================
Physics-informed features for transmon qubit coherence loss channels:
  SM (45%), JTB (30%), SA (15%), MA (10%)
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler
import joblib
import os


def _safe_div(a, b, fill=0.0):
    return np.where(b != 0, a / b, fill)


def _normalize_components(components):
    normalized = []
    for c in components:
        c_arr = np.array(c, dtype=float)
        c_min, c_max = np.nanmin(c_arr), np.nanmax(c_arr)
        if c_max - c_min > 0:
            normalized.append((c_arr - c_min) / (c_max - c_min))
        else:
            normalized.append(np.zeros_like(c_arr))
    return normalized


def compute_oxide_formation_tendency(df):
    """SM+MA channel proxy (55%): higher oxide = more TLS defects."""
    features = {}
    if "mean_ElectronAffinity" in df.columns:
        features["oxide_ea_component"] = df["mean_ElectronAffinity"].values
        ea_std = df.get("std_ElectronAffinity", pd.Series(np.zeros(len(df)))).values
        features["oxide_ea_uniformity"] = _safe_div(ea_std, df["mean_ElectronAffinity"].values + 1e-10)
    if "mean_fie" in df.columns:
        features["oxide_fie_component"] = 1.0 / (df["mean_fie"].values + 1e-10)
    if "mean_FusionHeat" in df.columns:
        features["oxide_fh_component"] = df["mean_FusionHeat"].values
    components = list(features.values())
    if components:
        features["oxide_formation_tendency"] = np.mean(_normalize_components(components), axis=0)
    return pd.DataFrame(features, index=df.index)


def compute_crystallinity_score(df):
    """JTB channel proxy (30%): crystalline = fewer TLS."""
    features = {}
    if "mean_atomic_radius" in df.columns and "std_atomic_radius" in df.columns:
        cv = _safe_div(df["std_atomic_radius"].values, df["mean_atomic_radius"].values + 1e-10)
        features["crystal_radius_uniformity"] = 1.0 / (1.0 + cv)
    if "mean_Density" in df.columns and "std_Density" in df.columns:
        cv_d = _safe_div(df["std_Density"].values, df["mean_Density"].values + 1e-10)
        features["crystal_density_uniformity"] = 1.0 / (1.0 + cv_d)
    if "mean_ThermalConductivity" in df.columns:
        features["crystal_thermal_indicator"] = df["mean_ThermalConductivity"].values
    if "mean_atomic_mass" in df.columns and "std_atomic_mass" in df.columns:
        cv_am = _safe_div(df["std_atomic_mass"].values, df["mean_atomic_mass"].values + 1e-10)
        features["crystal_mass_uniformity"] = 1.0 / (1.0 + cv_am)
    comps = [features[k] for k in features if k.startswith("crystal_")]
    if comps:
        features["crystallinity_score"] = np.mean(_normalize_components(comps), axis=0)
    return pd.DataFrame(features, index=df.index)


def compute_dielectric_loss_proxy(df):
    """Cross-channel TLS coupling proxy."""
    features = {}
    if "mean_Valence" in df.columns:
        features["diel_valence_screening"] = df["mean_Valence"].values
    if "mean_ElectronAffinity" in df.columns:
        features["diel_polarizability"] = df["mean_ElectronAffinity"].values
    if "mean_ThermalConductivity" in df.columns:
        features["diel_phonon_coupling"] = df["mean_ThermalConductivity"].values
    if "diel_valence_screening" in features and "diel_polarizability" in features:
        s = np.array(features["diel_valence_screening"], dtype=float)
        p = np.array(features["diel_polarizability"], dtype=float)
        s_norm = (s - np.nanmin(s)) / (np.nanmax(s) - np.nanmin(s) + 1e-10)
        p_norm = (p - np.nanmin(p)) / (np.nanmax(p) - np.nanmin(p) + 1e-10)
        features["dielectric_loss_proxy"] = 0.5 * (1.0 - s_norm) + 0.5 * p_norm
    return pd.DataFrame(features, index=df.index)


def compute_surface_energy_proxy(df):
    """SA+MA channel proxy (25%): surface contamination resistance."""
    features = {}
    if "mean_FusionHeat" in df.columns:
        features["surf_cohesive_energy"] = df["mean_FusionHeat"].values
    if "mean_Density" in df.columns:
        features["surf_packing_density"] = df["mean_Density"].values
    if "mean_atomic_radius" in df.columns:
        features["surf_compactness"] = 1.0 / (df["mean_atomic_radius"].values + 1e-10)
    comps = [features[k] for k in features if k.startswith("surf_")]
    if comps:
        features["surface_stability_score"] = np.mean(_normalize_components(comps), axis=0)
    return pd.DataFrame(features, index=df.index)


def compute_cryogenic_compatibility(df):
    """Operating feasibility at 15 mK."""
    features = {}
    if "mean_ThermalConductivity" in df.columns:
        features["cryo_thermal"] = df["mean_ThermalConductivity"].values
    if "mean_Density" in df.columns and "std_Density" in df.columns:
        features["cryo_phase_stability"] = 1.0 / (1.0 + _safe_div(
            df["std_Density"].values, df["mean_Density"].values + 1e-10))
    if "mean_atomic_mass" in df.columns:
        features["cryo_phonon_suppression"] = df["mean_atomic_mass"].values
    comps = [features[k] for k in features if k.startswith("cryo_")]
    if comps:
        features["cryogenic_compatibility"] = np.mean(_normalize_components(comps), axis=0)
    return pd.DataFrame(features, index=df.index)


def compute_coherence_potential(eng_df):
    """Final composite score weighted by loss channel contribution."""
    score = np.zeros(len(eng_df))
    w = 0.0
    if "oxide_formation_tendency" in eng_df.columns:
        score += 0.55 * (1.0 - eng_df["oxide_formation_tendency"].values)
        w += 0.55
    if "crystallinity_score" in eng_df.columns:
        score += 0.30 * eng_df["crystallinity_score"].values
        w += 0.30
    if "surface_stability_score" in eng_df.columns:
        score += 0.15 * eng_df["surface_stability_score"].values
        w += 0.15
    return score / w if w > 0 else score


def engineer_features(X, fit_scaler=True, scaler=None, scaler_path="data/scaler.pkl"):
    """Full feature engineering pipeline."""
    print("\n[ENGINEERING] Computing physics-informed features...")
    
    oxide_df = compute_oxide_formation_tendency(X)
    crystal_df = compute_crystallinity_score(X)
    diel_df = compute_dielectric_loss_proxy(X)
    surface_df = compute_surface_energy_proxy(X)
    cryo_df = compute_cryogenic_compatibility(X)
    
    engineered_only = pd.concat([oxide_df, crystal_df, diel_df, surface_df, cryo_df], axis=1)
    engineered_only["coherence_potential"] = compute_coherence_potential(engineered_only)
    
    X_combined = pd.concat([X, engineered_only], axis=1)
    X_combined = X_combined.replace([np.inf, -np.inf], np.nan).fillna(X_combined.median())
    
    if fit_scaler:
        scaler = RobustScaler()
        X_scaled = pd.DataFrame(scaler.fit_transform(X_combined), columns=X_combined.columns, index=X_combined.index)
        os.makedirs(os.path.dirname(scaler_path) if os.path.dirname(scaler_path) else ".", exist_ok=True)
        joblib.dump(scaler, scaler_path)
    else:
        X_scaled = pd.DataFrame(scaler.transform(X_combined), columns=X_combined.columns, index=X_combined.index)
    
    feature_info = {
        "original_count": len(X.columns),
        "engineered_count": len(engineered_only.columns),
        "total_count": X_scaled.shape[1],
        "original_features": list(X.columns),
        "engineered_features": list(engineered_only.columns),
        "all_features": list(X_scaled.columns),
        "channel_mapping": {
            "SM_45pct": [f for f in engineered_only.columns if "oxide" in f],
            "JTB_30pct": [f for f in engineered_only.columns if "crystal" in f],
            "SA_15pct": [f for f in engineered_only.columns if "surf" in f],
            "MA_10pct": [f for f in engineered_only.columns if "oxide" in f],
            "TLS_coupling": [f for f in engineered_only.columns if "diel" in f],
            "cryogenic": [f for f in engineered_only.columns if "cryo" in f],
            "composite": ["coherence_potential"],
        }
    }
    
    print(f"[ENGINEERING] {feature_info['original_count']} original + "
          f"{feature_info['engineered_count']} engineered = {feature_info['total_count']} total features")
    return X_scaled, scaler, feature_info


def engineer_splits(splits, scaler_path="data/scaler.pkl"):
    """Apply feature engineering to all splits (fit on train only)."""
    print("\n" + "=" * 70)
    print("  FEATURE ENGINEERING — PHYSICS-INFORMED TRANSMON FEATURES")
    print("=" * 70)
    
    X_train, y_train = splits["train"]
    X_val, y_val = splits["val"]
    X_test, y_test = splits["test"]
    
    X_train_eng, scaler, feature_info = engineer_features(X_train, fit_scaler=True, scaler_path=scaler_path)
    X_val_eng, _, _ = engineer_features(X_val, fit_scaler=False, scaler=scaler)
    X_test_eng, _, _ = engineer_features(X_test, fit_scaler=False, scaler=scaler)
    
    engineered_splits = {
        "train": (X_train_eng, y_train),
        "val": (X_val_eng, y_val),
        "test": (X_test_eng, y_test),
    }
    
    print(f"\n[DONE] All splits engineered.")
    for name, (sx, sy) in engineered_splits.items():
        print(f"  {name:5s}: {sx.shape}")
    print("=" * 70)
    return engineered_splits, scaler, feature_info
