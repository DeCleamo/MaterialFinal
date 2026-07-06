"""
Stacking Pipeline — Stacked Generalization with OOF Leakage Prevention
========================================================================
Implements the 3-stage stacked generalization architecture:

  Stage 1: Feature Extractors (OOF-trained)
    - Neural Network → 32-dim latent embedding
    - Random Forest → scalar Tc prediction
    Both generate out-of-fold (OOF) outputs for training, and honest
    predictions/embeddings from fully-trained models for test.

  Stage 2: Meta-Fusion Matrix Assembly
    - Original features + matminer features + physics proxies
    + 32 NN embedding dims + 1 RF prediction
    = ~170-200 dim super-feature matrix

  Stage 3: XGBoost Judge
    - Trained on meta-fusion matrix
    - Final Tc prediction

Leakage Prevention (Wolpert, 1992):
  Training rows get OOF predictions/embeddings (each sample predicted by
  a model that never saw it). Test rows get predictions from models
  retrained on the full training set.

Reference: Wolpert, D.H. (1992). "Stacked Generalization."
           Neural Networks, 5(2), 241-259.
"""

import numpy as np
import pandas as pd
import time
import os
import json
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import joblib

from src.models import (
    create_random_forest,
    create_xgboost,
    NeuralNetWrapper,
    get_model,
)


# ═══════════════════════════════════════════════════════════════
# STAGE 1A: OUT-OF-FOLD RANDOM FOREST PREDICTIONS
# ═══════════════════════════════════════════════════════════════

def generate_oof_rf_predictions(X_train, y_train, X_test, n_splits=5, rf_params=None):
    """
    Generate leak-free OOF predictions from Random Forest.

    For training set: Each sample's prediction comes from a model trained
    on the other (n_splits-1) folds — the model never saw that sample.

    For test set: RF is retrained on ALL training data, then predicts test.

    Args:
        X_train: Training features (pd.DataFrame)
        y_train: Training targets (pd.DataFrame or Series)
        X_test: Test features (pd.DataFrame)
        n_splits: Number of K-Fold splits
        rf_params: Optional dict of RF hyperparameters

    Returns:
        tuple: (oof_train_preds, test_preds, rf_final_model)
            - oof_train_preds: np.array of shape (n_train,) — OOF predictions
            - test_preds: np.array of shape (n_test,) — honest predictions
            - rf_final_model: RF model trained on full training set
    """
    print(f"\n  [STAGE 1A] Generating OOF Random Forest predictions ({n_splits}-fold)...")

    X_arr = X_train.values if hasattr(X_train, "values") else X_train
    y_arr = y_train.values.ravel() if hasattr(y_train, "values") else y_train.ravel()

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof_preds = np.zeros(len(X_arr))

    for fold, (train_idx, holdout_idx) in enumerate(kf.split(X_arr)):
        rf = create_random_forest(**(rf_params or {}))
        rf.fit(X_arr[train_idx], y_arr[train_idx])
        oof_preds[holdout_idx] = rf.predict(X_arr[holdout_idx])

        fold_r2 = r2_score(y_arr[holdout_idx], oof_preds[holdout_idx])
        print(f"    Fold {fold+1}/{n_splits}: R² = {fold_r2:.4f}")

    oof_r2 = r2_score(y_arr, oof_preds)
    oof_rmse = np.sqrt(mean_squared_error(y_arr, oof_preds))
    print(f"  [RF OOF] Overall: R² = {oof_r2:.4f}, RMSE = {oof_rmse:.2f} K")

    # Retrain on full training set for honest test predictions
    print(f"  [RF] Retraining on full training set ({len(X_arr)} samples)...")
    rf_final = create_random_forest(**(rf_params or {}))
    rf_final.fit(X_arr, y_arr)
    test_preds = rf_final.predict(X_test.values if hasattr(X_test, "values") else X_test)

    return oof_preds, test_preds, rf_final


# ═══════════════════════════════════════════════════════════════
# STAGE 1B: OUT-OF-FOLD NEURAL NETWORK EMBEDDINGS
# ═══════════════════════════════════════════════════════════════

def generate_oof_nn_embeddings(X_train, y_train, X_test, n_splits=5,
                                embedding_dim=32, nn_epochs=300):
    """
    Generate leak-free OOF embeddings from the Neural Network.

    For training set: Each sample's 32-dim embedding comes from a model
    trained on the other folds — the model never saw that sample.

    For test set: NN is retrained on ALL training data, then extracts
    embeddings from the test set.

    Args:
        X_train: Training features (pd.DataFrame)
        y_train: Training targets (pd.DataFrame or Series)
        X_test: Test features (pd.DataFrame)
        n_splits: Number of K-Fold splits
        embedding_dim: Dimension of the NN embedding layer
        nn_epochs: Number of training epochs for the NN

    Returns:
        tuple: (oof_train_embeddings, test_embeddings, oof_train_preds,
                test_preds, nn_final_model)
            - oof_train_embeddings: np.array of shape (n_train, embedding_dim)
            - test_embeddings: np.array of shape (n_test, embedding_dim)
            - oof_train_preds: np.array of shape (n_train,) — OOF Tc predictions
            - test_preds: np.array of shape (n_test,) — honest Tc predictions
            - nn_final_model: NN model trained on full training set
    """
    print(f"\n  [STAGE 1B] Generating OOF Neural Network embeddings ({n_splits}-fold, {embedding_dim}-dim)...")

    n_features = X_train.shape[1]
    X_arr = X_train.values if hasattr(X_train, "values") else X_train
    y_arr = y_train.values.ravel() if hasattr(y_train, "values") else y_train.ravel()

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    oof_embeddings = np.zeros((len(X_arr), embedding_dim))
    oof_preds = np.zeros(len(X_arr))

    for fold, (train_idx, holdout_idx) in enumerate(kf.split(X_arr)):
        print(f"\n    Fold {fold+1}/{n_splits}:")

        # Create fresh NN for this fold
        nn_fold = NeuralNetWrapper(
            input_dim=n_features,
            embedding_dim=embedding_dim,
            epochs=nn_epochs,
            batch_size=256,
        )

        # Prepare fold data as DataFrames (NN wrapper expects them)
        X_tr_fold = pd.DataFrame(X_arr[train_idx], columns=X_train.columns if hasattr(X_train, "columns") else None)
        y_tr_fold = pd.DataFrame(y_arr[train_idx], columns=["critical_temp"])
        X_ho_fold = pd.DataFrame(X_arr[holdout_idx], columns=X_train.columns if hasattr(X_train, "columns") else None)
        y_ho_fold = pd.DataFrame(y_arr[holdout_idx], columns=["critical_temp"])

        # Train on this fold
        nn_fold.fit(X_tr_fold, y_tr_fold, X_val=X_ho_fold, y_val=y_ho_fold)

        # Extract OOF embeddings and predictions (from UNSEEN fold)
        oof_embeddings[holdout_idx] = nn_fold.extract_embedding(X_ho_fold)
        oof_preds[holdout_idx] = nn_fold.predict(X_ho_fold)

        fold_r2 = r2_score(y_arr[holdout_idx], oof_preds[holdout_idx])
        print(f"    Fold {fold+1} R² = {fold_r2:.4f}")

    oof_r2 = r2_score(y_arr, oof_preds)
    oof_rmse = np.sqrt(mean_squared_error(y_arr, oof_preds))
    print(f"\n  [NN OOF] Overall: R² = {oof_r2:.4f}, RMSE = {oof_rmse:.2f} K")

    # Retrain on full training set for honest test embeddings
    print(f"  [NN] Retraining on full training set ({len(X_arr)} samples)...")
    nn_final = NeuralNetWrapper(
        input_dim=n_features,
        embedding_dim=embedding_dim,
        epochs=nn_epochs,
        batch_size=256,
    )
    X_train_df = pd.DataFrame(X_arr, columns=X_train.columns if hasattr(X_train, "columns") else None)
    y_train_df = pd.DataFrame(y_arr, columns=["critical_temp"])
    nn_final.fit(X_train_df, y_train_df)

    test_embeddings = nn_final.extract_embedding(X_test)
    test_preds = nn_final.predict(X_test)

    return oof_embeddings, test_embeddings, oof_preds, test_preds, nn_final


# ═══════════════════════════════════════════════════════════════
# STAGE 2: META-FUSION MATRIX ASSEMBLY
# ═══════════════════════════════════════════════════════════════

def assemble_meta_matrix(X_raw, rf_preds, nn_embeddings, embedding_dim=32):
    """
    Assemble the meta-fusion matrix by concatenating:
      - Original features (81 UCI + matminer + physics proxies)
      - 32-dim NN embedding
      - 1 RF scalar prediction

    Args:
        X_raw: Original feature matrix (pd.DataFrame, already includes
               all engineered features)
        rf_preds: RF scalar predictions (np.array of shape (n,))
        nn_embeddings: NN embeddings (np.array of shape (n, embedding_dim))
        embedding_dim: Dimension of NN embeddings

    Returns:
        pd.DataFrame: Meta-fusion matrix with named columns
    """
    # Create embedding column names
    emb_cols = [f"nn_emb_{i}" for i in range(embedding_dim)]
    emb_df = pd.DataFrame(nn_embeddings, columns=emb_cols, index=X_raw.index)

    # RF prediction as a single column
    rf_df = pd.DataFrame({"rf_tc_prediction": rf_preds}, index=X_raw.index)

    # Concatenate: original features + NN embeddings + RF prediction
    meta_matrix = pd.concat([X_raw, emb_df, rf_df], axis=1)

    return meta_matrix


# ═══════════════════════════════════════════════════════════════
# STAGE 3: XGBOOST JUDGE
# ═══════════════════════════════════════════════════════════════

def train_xgboost_judge(X_train_meta, y_train, X_val_meta, y_val,
                         xgb_params=None):
    """
    Train the XGBoost judge on the meta-fusion matrix.

    The judge sees:
      - Raw material features (elemental properties)
      - Matminer features (Miedema, packing, etc.)
      - Physics-informed proxies (oxide tendency, crystallinity, etc.)
      - NN embeddings (learned non-linear interactions)
      - RF Tc prediction (tree-based signal)

    Args:
        X_train_meta: Training meta-fusion matrix
        y_train: Training targets
        X_val_meta: Validation meta-fusion matrix
        y_val: Validation targets
        xgb_params: Optional XGBoost hyperparameters

    Returns:
        tuple: (xgb_model, metrics_dict)
    """
    print(f"\n  [STAGE 3] Training XGBoost judge on meta-fusion matrix...")
    print(f"  Meta-matrix dimensions: {X_train_meta.shape[1]} features × {X_train_meta.shape[0]} samples")

    y_train_flat = y_train.values.ravel() if hasattr(y_train, "values") else y_train.ravel()
    y_val_flat = y_val.values.ravel() if hasattr(y_val, "values") else y_val.ravel()

    xgb = create_xgboost(**(xgb_params or {}))

    start = time.time()
    xgb.fit(
        X_train_meta, y_train_flat,
        eval_set=[(X_val_meta, y_val_flat)],
        verbose=False,
    )
    train_time = time.time() - start

    # Predictions
    pred_train = xgb.predict(X_train_meta)
    pred_val = xgb.predict(X_val_meta)

    metrics = {
        "model": "XGBoost_Judge",
        "train_r2": r2_score(y_train_flat, pred_train),
        "val_r2": r2_score(y_val_flat, pred_val),
        "train_mae": mean_absolute_error(y_train_flat, pred_train),
        "val_mae": mean_absolute_error(y_val_flat, pred_val),
        "train_rmse": np.sqrt(mean_squared_error(y_train_flat, pred_train)),
        "val_rmse": np.sqrt(mean_squared_error(y_val_flat, pred_val)),
        "train_time_sec": train_time,
        "meta_matrix_dim": X_train_meta.shape[1],
    }

    print(f"\n  ┌─────────────────────────────────────────────┐")
    print(f"  │  XGBoost Judge Results                       │")
    print(f"  ├─────────────────────────────────────────────┤")
    print(f"  │  Train R²:  {metrics['train_r2']:.4f}                          │")
    print(f"  │  Val   R²:  {metrics['val_r2']:.4f}                          │")
    print(f"  │  Train MAE: {metrics['train_mae']:.2f} K                        │")
    print(f"  │  Val   MAE: {metrics['val_mae']:.2f} K                        │")
    print(f"  │  Train RMSE:{metrics['train_rmse']:.2f} K                       │")
    print(f"  │  Val   RMSE:{metrics['val_rmse']:.2f} K                       │")
    print(f"  │  Training time: {train_time:.1f}s                    │")
    print(f"  │  Meta-matrix: {X_train_meta.shape[1]} features              │")
    print(f"  └─────────────────────────────────────────────┘")

    return xgb, metrics


# ═══════════════════════════════════════════════════════════════
# FULL STACKING PIPELINE
# ═══════════════════════════════════════════════════════════════

class StackingPipeline:
    """
    Full stacked generalization pipeline orchestrator.

    Manages the 3-stage flow:
      1. OOF feature extraction (RF predictions + NN embeddings)
      2. Meta-fusion matrix assembly
      3. XGBoost judge training

    Handles data leakage prevention via OOF for training,
    and honest full-retrain for test.
    """

    def __init__(self, n_splits=5, embedding_dim=32, nn_epochs=300,
                 rf_params=None, xgb_params=None):
        self.n_splits = n_splits
        self.embedding_dim = embedding_dim
        self.nn_epochs = nn_epochs
        self.rf_params = rf_params or {}
        self.xgb_params = xgb_params or {}

        # Models (populated during fit)
        self.rf_final = None
        self.nn_final = None
        self.xgb_judge = None

        # Metrics
        self.stage1_metrics = {}
        self.stage3_metrics = {}

        # Feature info
        self.meta_feature_names = None

    def fit(self, X_train, y_train, X_val, y_val, skip_nn=False):
        """
        Run the full stacking pipeline.

        Args:
            X_train: Training features (already engineered)
            y_train: Training targets
            X_val: Validation features (already engineered)
            y_val: Validation targets
            skip_nn: If True, skip NN embedding (faster, for debugging)

        Returns:
            self
        """
        total_start = time.time()

        print("\n" + "═" * 70)
        print("  STACKED GENERALIZATION PIPELINE")
        print("  Architecture: [RF + NN] → XGBoost Judge")
        print("  Leakage prevention: Out-of-Fold predictions (Wolpert, 1992)")
        print("═" * 70)

        # ─── Stage 1A: OOF Random Forest ─────────────────────
        print("\n" + "─" * 70)
        print("  STAGE 1A: Random Forest (Feature Extractor)")
        print("─" * 70)

        rf_oof_train, rf_test_pred, self.rf_final = generate_oof_rf_predictions(
            X_train, y_train, X_val,  # X_val serves as "test" here for assembly
            n_splits=self.n_splits,
            rf_params=self.rf_params,
        )

        self.stage1_metrics["rf_oof_r2"] = float(r2_score(
            y_train.values.ravel() if hasattr(y_train, "values") else y_train.ravel(),
            rf_oof_train
        ))

        # ─── Stage 1B: OOF Neural Network ────────────────────
        if not skip_nn:
            print("\n" + "─" * 70)
            print("  STAGE 1B: Neural Network (Embedding Extractor)")
            print("─" * 70)

            (nn_oof_emb_train, nn_test_emb, nn_oof_preds_train,
             nn_test_preds, self.nn_final) = generate_oof_nn_embeddings(
                X_train, y_train, X_val,
                n_splits=self.n_splits,
                embedding_dim=self.embedding_dim,
                nn_epochs=self.nn_epochs,
            )

            self.stage1_metrics["nn_oof_r2"] = float(r2_score(
                y_train.values.ravel() if hasattr(y_train, "values") else y_train.ravel(),
                nn_oof_preds_train
            ))
        else:
            print("\n  [SKIP] Neural Network skipped (--no-nn flag)")
            nn_oof_emb_train = np.zeros((len(X_train), self.embedding_dim))
            nn_test_emb = np.zeros((len(X_val), self.embedding_dim))
            nn_oof_preds_train = np.zeros(len(X_train))
            nn_test_preds = np.zeros(len(X_val))
            self.stage1_metrics["nn_oof_r2"] = 0.0

        # ─── Stage 2: Meta-Fusion Matrix ─────────────────────
        print("\n" + "─" * 70)
        print("  STAGE 2: Meta-Fusion Matrix Assembly")
        print("─" * 70)

        X_train_meta = assemble_meta_matrix(
            X_train, rf_oof_train, nn_oof_emb_train,
            embedding_dim=self.embedding_dim,
        )
        X_val_meta = assemble_meta_matrix(
            X_val, rf_test_pred, nn_test_emb,
            embedding_dim=self.embedding_dim,
        )

        self.meta_feature_names = list(X_train_meta.columns)

        print(f"  Training meta-matrix: {X_train_meta.shape}")
        print(f"  Validation meta-matrix: {X_val_meta.shape}")
        print(f"  Feature breakdown:")
        n_original = X_train.shape[1]
        print(f"    Original + matminer + physics: {n_original}")
        print(f"    NN embeddings:                 {self.embedding_dim}")
        print(f"    RF prediction:                 1")
        print(f"    Total:                         {X_train_meta.shape[1]}")

        # ─── Stage 3: XGBoost Judge ──────────────────────────
        print("\n" + "─" * 70)
        print("  STAGE 3: XGBoost Judge")
        print("─" * 70)

        self.xgb_judge, self.stage3_metrics = train_xgboost_judge(
            X_train_meta, y_train, X_val_meta, y_val,
            xgb_params=self.xgb_params,
        )

        total_time = time.time() - total_start
        self.stage3_metrics["total_pipeline_time"] = total_time

        print(f"\n{'═' * 70}")
        print(f"  STACKING PIPELINE COMPLETE")
        print(f"  Total time: {total_time:.1f}s")
        print(f"  Stage 1 RF OOF R²:  {self.stage1_metrics['rf_oof_r2']:.4f}")
        print(f"  Stage 1 NN OOF R²:  {self.stage1_metrics['nn_oof_r2']:.4f}")
        print(f"  Stage 3 Judge Val R²: {self.stage3_metrics['val_r2']:.4f}")
        print(f"{'═' * 70}")

        return self

    def predict(self, X, return_components=False):
        """
        Predict Tc using the full stacking pipeline.

        For new/test data:
          1. Generate RF prediction using rf_final
          2. Extract NN embedding using nn_final
          3. Assemble meta-matrix
          4. Predict with XGBoost judge

        Args:
            X: Features (pd.DataFrame, already engineered)
            return_components: If True, also return RF pred and NN embeddings

        Returns:
            np.array of Tc predictions (and optionally components)
        """
        # Stage 1: Feature extraction
        rf_pred = self.rf_final.predict(X.values if hasattr(X, "values") else X)

        if self.nn_final is not None:
            nn_emb = self.nn_final.extract_embedding(X)
        else:
            nn_emb = np.zeros((len(X), self.embedding_dim))

        # Stage 2: Meta-fusion matrix
        X_meta = assemble_meta_matrix(X, rf_pred, nn_emb, embedding_dim=self.embedding_dim)

        # Stage 3: XGBoost judge
        final_pred = self.xgb_judge.predict(X_meta)

        if return_components:
            return final_pred, rf_pred, nn_emb
        return final_pred

    def get_feature_importance(self):
        """
        Get feature importance from the XGBoost judge.

        Returns:
            dict: {feature_name: importance_score}
        """
        if self.xgb_judge is None:
            raise ValueError("Pipeline not fitted yet. Call fit() first.")

        importances = self.xgb_judge.feature_importances_
        feature_names = self.meta_feature_names

        imp_dict = dict(zip(feature_names, importances))
        imp_sorted = dict(sorted(imp_dict.items(), key=lambda x: x[1], reverse=True))
        return imp_sorted

    def save(self, output_dir="results/models"):
        """Save all pipeline components."""
        os.makedirs(output_dir, exist_ok=True)

        # Save RF
        joblib.dump(self.rf_final, os.path.join(output_dir, "rf_stage1.pkl"))

        # Save NN
        if self.nn_final is not None:
            import torch
            torch.save(
                self.nn_final.model.state_dict(),
                os.path.join(output_dir, "nn_stage1.pt")
            )
            joblib.dump(
                {"input_dim": self.nn_final.input_dim, "embedding_dim": self.embedding_dim},
                os.path.join(output_dir, "nn_stage1_config.pkl")
            )

        # Save XGBoost judge
        joblib.dump(self.xgb_judge, os.path.join(output_dir, "xgb_judge.pkl"))

        # Save pipeline config
        config = {
            "n_splits": self.n_splits,
            "embedding_dim": self.embedding_dim,
            "nn_epochs": self.nn_epochs,
            "meta_feature_names": self.meta_feature_names,
            "stage1_metrics": self.stage1_metrics,
            "stage3_metrics": {k: v for k, v in self.stage3_metrics.items()
                              if isinstance(v, (int, float, str))},
        }
        with open(os.path.join(output_dir, "stacking_config.json"), "w") as f:
            json.dump(config, f, indent=2)

        print(f"  [SAVED] Stacking pipeline → {output_dir}/")

    def leakage_diagnostic(self, X_train, y_train):
        """
        Diagnostic to verify no data leakage.

        If the OOF R² is much lower than direct train R², the pipeline
        is working correctly (no leakage). If OOF R² ≈ train R²,
        there may be leakage.

        Returns:
            dict with diagnostic results
        """
        y_flat = y_train.values.ravel() if hasattr(y_train, "values") else y_train.ravel()

        # Direct (potentially leaked) prediction
        direct_pred = self.predict(X_train)
        direct_r2 = r2_score(y_flat, direct_pred)

        # OOF R² from Stage 1
        rf_oof_r2 = self.stage1_metrics.get("rf_oof_r2", 0)
        nn_oof_r2 = self.stage1_metrics.get("nn_oof_r2", 0)

        gap = direct_r2 - self.stage3_metrics["val_r2"]

        diagnostic = {
            "direct_train_r2": direct_r2,
            "val_r2": self.stage3_metrics["val_r2"],
            "train_val_gap": gap,
            "rf_oof_r2": rf_oof_r2,
            "nn_oof_r2": nn_oof_r2,
            "leakage_risk": "HIGH" if gap > 0.05 else "LOW",
        }

        print(f"\n  ┌─── Leakage Diagnostic ──────────────────────┐")
        print(f"  │  Direct Train R²: {direct_r2:.4f}                     │")
        print(f"  │  Validation R²:   {self.stage3_metrics['val_r2']:.4f}                     │")
        print(f"  │  Gap:             {gap:.4f}                     │")
        print(f"  │  RF OOF R²:       {rf_oof_r2:.4f}                     │")
        print(f"  │  NN OOF R²:       {nn_oof_r2:.4f}                     │")
        print(f"  │  Leakage Risk:    {diagnostic['leakage_risk']}                        │")
        print(f"  └────────────────────────────────────────────────┘")

        if gap > 0.05:
            print("  ⚠ WARNING: Train-val gap > 0.05 — check for overfitting")
        else:
            print("  ✓ Gap is within acceptable range")

        return diagnostic


if __name__ == "__main__":
    print("Stacking pipeline module loaded successfully.")
    print("Use StackingPipeline class to run the full pipeline.")
    print("\nExample:")
    print("  pipeline = StackingPipeline(n_splits=5, embedding_dim=32)")
    print("  pipeline.fit(X_train, y_train, X_val, y_val)")
    print("  predictions = pipeline.predict(X_test)")
