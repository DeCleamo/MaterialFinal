"""
Matminer Feature Engineering Module
====================================
Composition-based featurization using matminer for materials informatics.

Uses the UCI Superconductivity dataset's chemical formulas (when available)
or falls back to element-level statistical features to generate physics-informed
descriptors via matminer's composition featurizers.

Featurizers used:
  - MagpieData: 132 elemental property statistics
  - Miedema: Formation enthalpy estimates
  - AtomicPackingEfficiency: Packing efficiency metrics
  - ElectronegativityDiff: Electronegativity difference features
  - OxidationStates: Oxidation state statistics
  - IonProperty: Ion property features
"""

import numpy as np
import pandas as pd
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


def _try_import_matminer():
    """Try to import matminer; return availability flag."""
    try:
        import matminer
        return True
    except ImportError:
        print("[WARN] matminer not installed. Run: pip install matminer pymatgen")
        print("[WARN] Falling back to manual composition features.")
        return False


def load_superconductors_with_formulas():
    """
    Load the superconductors dataset with chemical formulas via matminer.

    Returns:
        pd.DataFrame with 'formula' column and material properties,
        or None if matminer is not available.
    """
    if not _try_import_matminer():
        return None

    try:
        from matminer.datasets import load_dataset
        print("[MATMINER] Loading superconductors2018 dataset with formulas...")
        df = load_dataset("superconductors2018")
        print(f"[MATMINER] Loaded {len(df)} materials with formula column")
        return df
    except Exception as e:
        print(f"[MATMINER] Failed to load dataset: {e}")
        return None


def featurize_compositions(formulas_series, n_jobs=1):
    """
    Apply matminer composition featurizers to chemical formulas.

    Args:
        formulas_series: pd.Series of chemical formula strings
        n_jobs: number of parallel jobs for featurization

    Returns:
        pd.DataFrame of computed features (one row per formula)
    """
    if not _try_import_matminer():
        return pd.DataFrame(index=formulas_series.index)

    from pymatgen.core import Composition
    from matminer.featurizers.composition import (
        ElementProperty,
        Miedema,
        AtomicPackingEfficiency,
        ElectronegativityDiff,
        OxidationStates,
        IonProperty,
    )

    # Parse formulas into Composition objects
    print("[MATMINER] Parsing chemical formulas...")
    compositions = []
    valid_mask = []
    for i, formula in enumerate(formulas_series):
        try:
            comp = Composition(str(formula))
            compositions.append(comp)
            valid_mask.append(True)
        except Exception:
            compositions.append(None)
            valid_mask.append(False)

    valid_count = sum(valid_mask)
    print(f"[MATMINER] Parsed {valid_count}/{len(formulas_series)} formulas successfully")

    if valid_count == 0:
        print("[MATMINER] No valid formulas — skipping featurization")
        return pd.DataFrame(index=formulas_series.index)

    # Create working dataframe with valid compositions
    df_work = pd.DataFrame({
        "composition": compositions,
        "original_idx": formulas_series.index,
        "valid": valid_mask,
    })
    df_valid = df_work[df_work["valid"]].copy()

    all_features = []

    # ─── Featurizer 1: MagpieData (ElementProperty) ─────────
    # 132 features: mean, std, range, etc. of 22 elemental properties
    try:
        print("[MATMINER] Computing MagpieData features (132 descriptors)...")
        magpie = ElementProperty.from_preset("magpie")
        magpie.set_n_jobs(n_jobs)
        magpie_df = magpie.featurize_dataframe(
            df_valid[["composition"]].copy(), "composition",
            ignore_errors=True
        )
        magpie_cols = [c for c in magpie_df.columns if c != "composition"]
        all_features.append(magpie_df[magpie_cols])
        print(f"  ✓ MagpieData: {len(magpie_cols)} features")
    except Exception as e:
        print(f"  ✗ MagpieData failed: {e}")

    # ─── Featurizer 2: Miedema Formation Enthalpy ────────────
    try:
        print("[MATMINER] Computing Miedema formation enthalpy...")
        miedema = Miedema()
        miedema_df = miedema.featurize_dataframe(
            df_valid[["composition"]].copy(), "composition",
            ignore_errors=True
        )
        miedema_cols = [c for c in miedema_df.columns if c != "composition"]
        all_features.append(miedema_df[miedema_cols])
        print(f"  ✓ Miedema: {len(miedema_cols)} features")
    except Exception as e:
        print(f"  ✗ Miedema failed: {e}")

    # ─── Featurizer 3: AtomicPackingEfficiency ───────────────
    try:
        print("[MATMINER] Computing AtomicPackingEfficiency...")
        ape = AtomicPackingEfficiency()
        ape_df = ape.featurize_dataframe(
            df_valid[["composition"]].copy(), "composition",
            ignore_errors=True
        )
        ape_cols = [c for c in ape_df.columns if c != "composition"]
        all_features.append(ape_df[ape_cols])
        print(f"  ✓ AtomicPackingEfficiency: {len(ape_cols)} features")
    except Exception as e:
        print(f"  ✗ AtomicPackingEfficiency failed: {e}")

    # ─── Featurizer 4: ElectronegativityDiff ─────────────────
    try:
        print("[MATMINER] Computing ElectronegativityDiff...")
        en_diff = ElectronegativityDiff()
        en_df = en_diff.featurize_dataframe(
            df_valid[["composition"]].copy(), "composition",
            ignore_errors=True
        )
        en_cols = [c for c in en_df.columns if c != "composition"]
        all_features.append(en_df[en_cols])
        print(f"  ✓ ElectronegativityDiff: {len(en_cols)} features")
    except Exception as e:
        print(f"  ✗ ElectronegativityDiff failed: {e}")

    # ─── Featurizer 5: OxidationStates ───────────────────────
    try:
        print("[MATMINER] Computing OxidationStates...")
        ox = OxidationStates()
        ox_df = ox.featurize_dataframe(
            df_valid[["composition"]].copy(), "composition",
            ignore_errors=True
        )
        ox_cols = [c for c in ox_df.columns if c != "composition"]
        all_features.append(ox_df[ox_cols])
        print(f"  ✓ OxidationStates: {len(ox_cols)} features")
    except Exception as e:
        print(f"  ✗ OxidationStates failed: {e}")

    # ─── Featurizer 6: IonProperty ───────────────────────────
    try:
        print("[MATMINER] Computing IonProperty...")
        ion = IonProperty()
        ion_df = ion.featurize_dataframe(
            df_valid[["composition"]].copy(), "composition",
            ignore_errors=True
        )
        ion_cols = [c for c in ion_df.columns if c != "composition"]
        all_features.append(ion_df[ion_cols])
        print(f"  ✓ IonProperty: {len(ion_cols)} features")
    except Exception as e:
        print(f"  ✗ IonProperty failed: {e}")

    # ─── Combine all featurizer outputs ──────────────────────
    if not all_features:
        print("[MATMINER] No featurizers succeeded — returning empty")
        return pd.DataFrame(index=formulas_series.index)

    combined = pd.concat(all_features, axis=1)

    # Reindex to match original dataframe (fill invalid rows with NaN)
    result = pd.DataFrame(index=formulas_series.index, columns=combined.columns)
    result.loc[df_valid.index] = combined.values

    # Clean up
    result = result.apply(pd.to_numeric, errors="coerce")
    result = result.replace([np.inf, -np.inf], np.nan)

    # Fill NaN with column medians
    medians = result.median()
    result = result.fillna(medians)

    # Drop columns that are all zeros or have zero variance
    zero_var = result.columns[result.var() == 0]
    if len(zero_var) > 0:
        result = result.drop(columns=zero_var)
        print(f"[MATMINER] Dropped {len(zero_var)} zero-variance features")

    # Prefix all columns to avoid name collisions with UCI features
    result.columns = [f"mm_{c}" for c in result.columns]

    print(f"\n[MATMINER] Total matminer features: {result.shape[1]}")
    return result


def compute_manual_composition_features(df):
    """
    Fallback composition features when matminer is unavailable.

    Computes additional element-level interaction features from the
    existing UCI statistical columns (mean_*, std_*, range_*).

    Args:
        df: DataFrame with UCI features

    Returns:
        pd.DataFrame of manually computed composition features
    """
    features = {}

    # Miedema-like formation enthalpy proxy
    # ΔH_mix ∝ electronegativity_diff × atomic_size_diff
    if "mean_ElectronAffinity" in df.columns and "std_ElectronAffinity" in df.columns:
        if "mean_atomic_radius" in df.columns and "std_atomic_radius" in df.columns:
            en_diff = df["std_ElectronAffinity"].values
            r_diff = df["std_atomic_radius"].values
            features["manual_miedema_proxy"] = en_diff * r_diff

    # Atomic packing efficiency proxy
    # APE ∝ density / (atomic_mass × atomic_radius³)
    if all(c in df.columns for c in ["mean_Density", "mean_atomic_mass", "mean_atomic_radius"]):
        density = df["mean_Density"].values + 1e-10
        mass = df["mean_atomic_mass"].values + 1e-10
        radius = df["mean_atomic_radius"].values + 1e-10
        features["manual_packing_efficiency"] = density / (mass * radius ** 3 + 1e-10)

    # Electronegativity difference (Pauling) proxy
    if "std_ElectronAffinity" in df.columns and "mean_ElectronAffinity" in df.columns:
        features["manual_en_diff"] = (
            df["std_ElectronAffinity"].values /
            (df["mean_ElectronAffinity"].values + 1e-10)
        )

    # Valence electron concentration
    if "mean_Valence" in df.columns and "number_of_elements" in df.columns:
        features["manual_vec"] = (
            df["mean_Valence"].values * df["number_of_elements"].values
        )
    elif "mean_Valence" in df.columns:
        features["manual_vec"] = df["mean_Valence"].values

    # Ionic character proxy
    if "mean_fie" in df.columns and "mean_ElectronAffinity" in df.columns:
        ie = df["mean_fie"].values + 1e-10
        ea = df["mean_ElectronAffinity"].values + 1e-10
        features["manual_ionic_character"] = (ie - ea) / (ie + ea)

    # Size mismatch parameter (δ)
    # δ = sqrt(Σ c_i (1 - r_i/r_avg)²) — approximated from std/mean
    if "mean_atomic_radius" in df.columns and "std_atomic_radius" in df.columns:
        features["manual_size_mismatch"] = (
            df["std_atomic_radius"].values /
            (df["mean_atomic_radius"].values + 1e-10)
        )

    # Mixing entropy proxy: S_mix ∝ -Σ c_i ln(c_i) — use entropy features if available
    if "wtd_entropy_atomic_mass" in df.columns:
        features["manual_mixing_entropy"] = df["wtd_entropy_atomic_mass"].values

    result = pd.DataFrame(features, index=df.index)
    print(f"[MANUAL] Computed {result.shape[1]} fallback composition features")
    return result


if __name__ == "__main__":
    # Quick test
    print("Testing matminer features module...")

    if _try_import_matminer():
        df = load_superconductors_with_formulas()
        if df is not None:
            formulas = df.iloc[:100]["formula"]  # Test on first 100
            features = featurize_compositions(formulas)
            print(f"\nResult shape: {features.shape}")
            print(f"Feature columns: {list(features.columns[:10])}...")
    else:
        print("Matminer not available, testing manual features...")
        from data_loader import load_and_prepare
        splits, _, _ = load_and_prepare()
        X_train, _ = splits["train"]
        manual = compute_manual_composition_features(X_train)
        print(f"\nManual features shape: {manual.shape}")
