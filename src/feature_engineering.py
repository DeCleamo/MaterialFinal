"""Feature Engineering Module — Stacked Generalization Architecture
=================================================================
Physics-informed features for transmon qubit coherence loss channels:
  SM (45%), JTB (30%), SA (15%), MA (10%)

Feature sources:
  1. Original UCI features (81 elemental property statistics)
  2. Matminer composition features (Magpie, Miedema, APE, etc.)
  3. V1 transmon-specific features (oxide tendency, crystallinity, etc.)
  4. V2 BCS-inspired features (Debye proxy, e-ph coupling, coherence length)
  5. Pairwise interaction features (top-feature products/ratios)
  6. Statistical aggregation features (CV², range ratios)

All features are computed here and passed to the stacking pipeline where
the NN learns non-linear interactions and compresses them into embeddings.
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


# ═══════════════════════════════════════════════════════════════
# ORIGINAL TRANSMON-SPECIFIC FEATURES (V1)
# ═══════════════════════════════════════════════════════════════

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


# ═══════════════════════════════════════════════════════════════
# NEW V2 FEATURES: BCS-INSPIRED SUPERCONDUCTIVITY FEATURES
# ═══════════════════════════════════════════════════════════════

def compute_bcs_features(df):
    """
    BCS theory-inspired features for superconductor Tc prediction.

    Based on the BCS equation: Tc ≈ (θ_D / 1.45) * exp(-1.04(1+λ) / (λ - μ*(1+0.62λ)))
    where θ_D is Debye temperature, λ is electron-phonon coupling, μ is Coulomb pseudopotential.

    We create proxies for these quantities from available bulk features.
    """
    features = {}

    # Debye temperature proxy: θ_D ∝ sqrt(k_B / (M * V^(1/3)))
    # Using atomic mass and density as proxies
    if "mean_atomic_mass" in df.columns and "mean_Density" in df.columns:
        mass = df["mean_atomic_mass"].values + 1e-10
        density = df["mean_Density"].values + 1e-10
        features["bcs_debye_proxy"] = np.sqrt(density / mass)

    # Electron-phonon coupling proxy: λ ∝ N(EF) * <I²> / (M * <ω²>)
    # Using valence electrons as N(EF) proxy and thermal conductivity as phonon proxy
    if "mean_Valence" in df.columns and "mean_ThermalConductivity" in df.columns:
        valence = df["mean_Valence"].values + 1e-10
        thermal = df["mean_ThermalConductivity"].values + 1e-10
        features["bcs_eph_coupling_proxy"] = valence / np.sqrt(thermal)

    # McMillan Tc proxy: combines Debye and coupling
    if "bcs_debye_proxy" in features and "bcs_eph_coupling_proxy" in features:
        debye = features["bcs_debye_proxy"]
        coupling = features["bcs_eph_coupling_proxy"]
        d_norm = (debye - np.nanmin(debye)) / (np.nanmax(debye) - np.nanmin(debye) + 1e-10)
        c_norm = (coupling - np.nanmin(coupling)) / (np.nanmax(coupling) - np.nanmin(coupling) + 1e-10)
        features["bcs_mcmillan_proxy"] = d_norm * c_norm

    # Coherence length proxy: ξ ∝ ħv_F / (π * Δ) — Fermi velocity related to electron density
    if "mean_Density" in df.columns and "mean_Valence" in df.columns:
        density = df["mean_Density"].values + 1e-10
        valence = df["mean_Valence"].values + 1e-10
        # Fermi velocity proxy ∝ (electron density)^(1/3) / mass
        if "mean_atomic_mass" in df.columns:
            mass = df["mean_atomic_mass"].values + 1e-10
            features["bcs_coherence_length_proxy"] = (density * valence) ** (1/3) / mass

    # London penetration depth proxy: λ_L ∝ sqrt(m / (n_s * e²))
    if "mean_atomic_mass" in df.columns and "mean_Density" in df.columns and "mean_Valence" in df.columns:
        mass = df["mean_atomic_mass"].values + 1e-10
        density = df["mean_Density"].values + 1e-10
        valence = df["mean_Valence"].values + 1e-10
        features["bcs_penetration_depth_proxy"] = np.sqrt(mass / (density * valence + 1e-10))

    # Ginzburg-Landau parameter proxy: κ = λ_L / ξ (type I vs type II)
    if "bcs_coherence_length_proxy" in features and "bcs_penetration_depth_proxy" in features:
        xi = features["bcs_coherence_length_proxy"] + 1e-10
        lam = features["bcs_penetration_depth_proxy"]
        features["bcs_gl_parameter"] = lam / xi

    return pd.DataFrame(features, index=df.index)


# ═══════════════════════════════════════════════════════════════
# NEW V2 FEATURES: PAIRWISE INTERACTIONS
# ═══════════════════════════════════════════════════════════════

def compute_interaction_features(df):
    """
    Pairwise interaction features from top-importance features.
    Products and ratios of the most predictive features to capture
    non-linear relationships that single features miss.
    """
    features = {}

    # Top feature pairs identified from V1 feature importance analysis
    interaction_pairs = [
        ("range_ThermalConductivity", "range_atomic_radius"),
        ("range_ThermalConductivity", "wtd_entropy_Valence"),
        ("range_ThermalConductivity", "wtd_mean_Valence"),
        ("range_atomic_radius", "wtd_entropy_Valence"),
        ("wtd_std_ThermalConductivity", "std_ThermalConductivity"),
        ("wtd_entropy_Valence", "wtd_mean_Valence"),
        ("range_fie", "mean_fie"),
        ("wtd_entropy_atomic_mass", "mean_atomic_mass"),
    ]

    for col_a, col_b in interaction_pairs:
        if col_a in df.columns and col_b in df.columns:
            a = df[col_a].values.astype(float)
            b = df[col_b].values.astype(float)

            # Product interaction
            features[f"interact_{col_a[:15]}_x_{col_b[:15]}"] = a * b

            # Ratio interaction (safe division)
            features[f"ratio_{col_a[:15]}_div_{col_b[:15]}"] = _safe_div(a, b + 1e-10)

    return pd.DataFrame(features, index=df.index)


# ═══════════════════════════════════════════════════════════════
# NEW V2 FEATURES: STATISTICAL AGGREGATION
# ═══════════════════════════════════════════════════════════════

def compute_statistical_features(df):
    """
    Higher-order statistical features: skewness and kurtosis proxies.
    These capture distributional asymmetry and tail behavior of element-level
    properties, which correlate with structural disorder.
    """
    features = {}

    # For key properties, compute coefficient of variation and range/mean ratio
    key_properties = [
        "ThermalConductivity", "atomic_radius", "Valence",
        "ElectronAffinity", "Density", "atomic_mass", "fie",
    ]

    for prop in key_properties:
        mean_col = f"mean_{prop}"
        std_col = f"std_{prop}"
        range_col = f"range_{prop}"

        if mean_col in df.columns and std_col in df.columns:
            mean_val = df[mean_col].values + 1e-10
            std_val = df[std_col].values

            # Coefficient of variation squared (related to variance ratio)
            features[f"cv_squared_{prop}"] = (std_val / mean_val) ** 2

        if range_col in df.columns and mean_col in df.columns:
            range_val = df[range_col].values
            mean_val = df[mean_col].values + 1e-10

            # Range-to-mean ratio (dispersion measure)
            features[f"range_ratio_{prop}"] = range_val / mean_val

    # Cross-property interactions: thermal × electronic
    if "mean_ThermalConductivity" in df.columns and "mean_Valence" in df.columns:
        features["thermal_electronic_coupling"] = (
            df["mean_ThermalConductivity"].values * df["mean_Valence"].values
        )

    if "mean_Density" in df.columns and "mean_atomic_radius" in df.columns:
        features["packing_efficiency"] = (
            df["mean_Density"].values * df["mean_atomic_radius"].values ** 3
        )

    return pd.DataFrame(features, index=df.index)


# ═══════════════════════════════════════════════════════════════
# MAIN FEATURE ENGINEERING PIPELINE
# ═══════════════════════════════════════════════════════════════

def engineer_features(X, fit_scaler=True, scaler=None, scaler_path="data/scaler.pkl",
                      matminer_features=None):
    """
    Full feature engineering pipeline.

    Combines:
      - Original UCI features (81)
      - Matminer composition features (if provided)
      - V1 transmon-specific features (oxide, crystallinity, etc.)
      - V2 BCS-inspired features (Debye, coupling, coherence length)
      - Pairwise interaction features
      - Statistical aggregation features

    These combined features form the input to Stage 1 of the stacking
    pipeline (NN + RF), so all features get processed twice — once
    directly by XGBoost, and once compressed through the NN into embeddings.

    Args:
        X: Original features DataFrame
        fit_scaler: Whether to fit the scaler (True for training set)
        scaler: Pre-fitted scaler (used when fit_scaler=False)
        scaler_path: Where to save the fitted scaler
        matminer_features: Optional DataFrame of matminer features to merge

    Returns:
        tuple: (X_scaled, scaler, feature_info)
    """
    print("\n[ENGINEERING] Computing physics-informed features...")

    # V1 features (transmon decoherence channels)
    oxide_df = compute_oxide_formation_tendency(X)
    crystal_df = compute_crystallinity_score(X)
    diel_df = compute_dielectric_loss_proxy(X)
    surface_df = compute_surface_energy_proxy(X)
    cryo_df = compute_cryogenic_compatibility(X)

    # V2 features (BCS-inspired + interactions + statistics)
    bcs_df = compute_bcs_features(X)
    interaction_df = compute_interaction_features(X)
    stats_df = compute_statistical_features(X)

    # Combine all engineered features
    engineered_only = pd.concat([
        oxide_df, crystal_df, diel_df, surface_df, cryo_df,
        bcs_df, interaction_df, stats_df,
    ], axis=1)
    engineered_only["coherence_potential"] = compute_coherence_potential(engineered_only)

    # Merge matminer features if provided
    if matminer_features is not None and len(matminer_features.columns) > 0:
        # Align indices
        mm_aligned = matminer_features.reindex(X.index)
        mm_aligned = mm_aligned.fillna(mm_aligned.median())
        X_combined = pd.concat([X, mm_aligned, engineered_only], axis=1)
        matminer_count = len(mm_aligned.columns)
        matminer_cols = list(mm_aligned.columns)
        print(f"[ENGINEERING] Merged {matminer_count} matminer features")
    else:
        X_combined = pd.concat([X, engineered_only], axis=1)
        matminer_count = 0
        matminer_cols = []

    X_combined = X_combined.replace([np.inf, -np.inf], np.nan).fillna(X_combined.median())

    if fit_scaler:
        scaler = RobustScaler()
        X_scaled = pd.DataFrame(scaler.fit_transform(X_combined), columns=X_combined.columns, index=X_combined.index)
        os.makedirs(os.path.dirname(scaler_path) if os.path.dirname(scaler_path) else ".", exist_ok=True)
        joblib.dump(scaler, scaler_path)
    else:
        X_scaled = pd.DataFrame(scaler.transform(X_combined), columns=X_combined.columns, index=X_combined.index)

    # Categorize engineered features by source
    v1_features = list(oxide_df.columns) + list(crystal_df.columns) + \
                  list(diel_df.columns) + list(surface_df.columns) + list(cryo_df.columns)
    v2_features = list(bcs_df.columns) + list(interaction_df.columns) + list(stats_df.columns)

    feature_info = {
        "original_count": len(X.columns),
        "matminer_count": matminer_count,
        "engineered_count": len(engineered_only.columns),
        "v1_engineered_count": len(v1_features),
        "v2_engineered_count": len(v2_features),
        "total_count": X_scaled.shape[1],
        "original_features": list(X.columns),
        "matminer_features": matminer_cols,
        "engineered_features": list(engineered_only.columns),
        "v1_features": v1_features,
        "v2_features": v2_features + ["coherence_potential"],
        "all_features": list(X_scaled.columns),
        "channel_mapping": {
            "SM_45pct": [f for f in engineered_only.columns if "oxide" in f],
            "JTB_30pct": [f for f in engineered_only.columns if "crystal" in f],
            "SA_15pct": [f for f in engineered_only.columns if "surf" in f],
            "MA_10pct": [f for f in engineered_only.columns if "oxide" in f],
            "TLS_coupling": [f for f in engineered_only.columns if "diel" in f],
            "cryogenic": [f for f in engineered_only.columns if "cryo" in f],
            "BCS_theory": [f for f in engineered_only.columns if "bcs" in f],
            "matminer": matminer_cols,
            "interactions": [f for f in engineered_only.columns if "interact" in f or "ratio_" in f],
            "statistics": [f for f in engineered_only.columns if "cv_squared" in f or "range_ratio" in f
                          or f in ["thermal_electronic_coupling", "packing_efficiency"]],
            "composite": ["coherence_potential"],
        }
    }

    print(f"[ENGINEERING] {feature_info['original_count']} original + "
          f"{matminer_count} matminer + "
          f"{feature_info['engineered_count']} engineered "
          f"({feature_info['v1_engineered_count']} V1 + {feature_info['v2_engineered_count']} V2) "
          f"= {feature_info['total_count']} total features")
    return X_scaled, scaler, feature_info


def engineer_splits(splits, scaler_path="data/scaler.pkl",
                    matminer_features_dict=None):
    """
    Apply feature engineering to all splits (fit scaler on train only).

    Args:
        splits: dict with train/val/test splits
        scaler_path: where to save fitted scaler
        matminer_features_dict: optional dict of {split_name: matminer_df}
            e.g. {"train": mm_train, "val": mm_val, "test": mm_test}

    Returns:
        tuple: (engineered_splits, scaler, feature_info)
    """
    print("\n" + "=" * 70)
    print("  FEATURE ENGINEERING — STACKED GENERALIZATION ARCHITECTURE")
    print("  Sources: UCI + Matminer + Transmon Physics + BCS Theory")
    print("=" * 70)

    X_train, y_train = splits["train"]
    X_val, y_val = splits["val"]
    X_test, y_test = splits["test"]

    mm_train = matminer_features_dict.get("train") if matminer_features_dict else None
    mm_val = matminer_features_dict.get("val") if matminer_features_dict else None
    mm_test = matminer_features_dict.get("test") if matminer_features_dict else None

    X_train_eng, scaler, feature_info = engineer_features(
        X_train, fit_scaler=True, scaler_path=scaler_path,
        matminer_features=mm_train,
    )
    X_val_eng, _, _ = engineer_features(
        X_val, fit_scaler=False, scaler=scaler,
        matminer_features=mm_val,
    )
    X_test_eng, _, _ = engineer_features(
        X_test, fit_scaler=False, scaler=scaler,
        matminer_features=mm_test,
    )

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


def shap_feature_selection(model, X, feature_names, threshold=0.001, max_samples=500):
    """
    SHAP-guided feature selection: remove features with near-zero SHAP values.

    Args:
        model: Trained model (tree-based)
        X: Feature matrix
        feature_names: List of feature names
        threshold: Minimum mean |SHAP| to keep a feature
        max_samples: Max samples for SHAP computation

    Returns:
        list: Feature names to keep
    """
    import shap

    print("\n[SHAP-SELECT] Running SHAP-guided feature selection...")

    if len(X) > max_samples:
        X_sample = X.sample(n=max_samples, random_state=42) if hasattr(X, "sample") else X[:max_samples]
    else:
        X_sample = X

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    keep_mask = mean_abs_shap >= threshold
    kept_features = [f for f, keep in zip(feature_names, keep_mask) if keep]
    removed = len(feature_names) - len(kept_features)

    print(f"[SHAP-SELECT] Kept {len(kept_features)}/{len(feature_names)} features "
          f"(removed {removed} with mean |SHAP| < {threshold})")

    return kept_features
