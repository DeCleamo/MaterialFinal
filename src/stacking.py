"""
Stacking Pipeline — Fixed Meta-Fusion Architecture
====================================================
Implements Wolpert (1992) stacked generalization properly:

  Stage 1: RF + NN trained via K-Fold OOF on training data
    → rf_oof_predictions (N × 1)
    → nn_oof_embeddings  (N × 32)

  Stage 2: Meta-learner trained on ONLY Stage 1 outputs (33 features)
    → XGBoost Judge  (primary)
    → RidgeCV        (baseline comparison)

The critical fix: the meta-matrix contains ONLY Stage 1 outputs,
not the original 149 features. This prevents the judge from memorizing
raw features and forces it to learn how to blend the base models.
"""

import numpy as np
import pandas as pd
import os
import json
import time
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.linear_model import RidgeCV
from xgboost import XGBRegressor

from src.models import create_random_forest, NeuralNetWrapper


class StackingPipeline:
    """
    Two-stage stacking ensemble for Tc prediction.

    Stage 1 (Base models — trained via OOF):
      - RandomForest → scalar Tc predictions
      - NeuralNetwork → 32-dim latent embeddings

    Stage 2 (Meta-learner — trained on 33-feature meta-matrix):
      - XGBoost Judge (primary)
      - RidgeCV (baseline)

    Args:
        n_splits: Number of K-Fold splits for OOF generation (default: 5)
        embedding_dim: NN embedding dimension (default: 32)
        nn_epochs: Max NN training epochs (default: 300)
        skip_nn: If True, skip NN and use RF-only meta-matrix (2 features)
    """

    def __init__(self, n_splits=5, embedding_dim=32, nn_epochs=300, skip_nn=False):
        self.n_splits = n_splits
        self.embedding_dim = embedding_dim
        self.nn_epochs = nn_epochs
        self.skip_nn = skip_nn

        # Stage 1 models (one per fold)
        self.rf_models = []
        self.nn_models = []

        # Final Stage 1 models (trained on full training set for inference)
        self.rf_final = None
        self.nn_final = None

        # Stage 2 meta-learners
        self.xgb_judge = None
        self.ridge_judge = None

        # Metrics
        self.stage1_metrics = {}
        self.stage2_metrics = {}

    def _build_meta_matrix(self, rf_preds, nn_embeds):
        """
        Build the meta-fusion matrix from Stage 1 outputs ONLY.

        Args:
            rf_preds: RF predictions, shape (N,)
            nn_embeds: NN embeddings, shape (N, embedding_dim) or None

        Returns:
            np.ndarray of shape (N, 33) or (N, 1) if no NN
        """
        parts = [rf_preds.reshape(-1, 1)]
        if nn_embeds is not None:
            parts.append(nn_embeds)
        return np.hstack(parts)

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        """
        Train the full stacking pipeline.

        1. Generate OOF predictions/embeddings via K-Fold
        2. Train meta-learners on OOF meta-matrix
        3. Retrain Stage 1 models on full training set for inference

        Args:
            X_train: Training features (DataFrame or ndarray)
            y_train: Training targets
            X_val: Validation features (optional, for Stage 2 evaluation)
            y_val: Validation targets (optional)
        """
        X_arr = X_train.values if hasattr(X_train, "values") else np.array(X_train)
        y_arr = y_train.values.ravel() if hasattr(y_train, "values") else np.ravel(y_train)
        n_samples, n_features = X_arr.shape

        print(f"\n  ┌─── STACKING PIPELINE ───────────────────────────┐")
        print(f"  │  Samples:      {n_samples:,}                            │")
        print(f"  │  Features:     {n_features}                             │")
        print(f"  │  K-Folds:      {self.n_splits}                               │")
        print(f"  │  Skip NN:      {self.skip_nn}                           │")
        print(f"  │  Meta-matrix:  {1 + (0 if self.skip_nn else self.embedding_dim)} features (NOT {n_features + 1 + self.embedding_dim})  │")
        print(f"  └────────────────────────────────────────────────┘")

        # ── Stage 1: OOF Generation ──────────────────────────────
        print("\n  ── Stage 1: Out-of-Fold Generation ──")
        t0 = time.time()

        rf_oof = np.zeros(n_samples)
        nn_oof = np.zeros((n_samples, self.embedding_dim)) if not self.skip_nn else None

        kf = KFold(n_splits=self.n_splits, shuffle=True, random_state=42)

        for fold_idx, (train_idx, oof_idx) in enumerate(kf.split(X_arr)):
            print(f"\n    Fold {fold_idx + 1}/{self.n_splits}:")
            X_fold_train, y_fold_train = X_arr[train_idx], y_arr[train_idx]
            X_fold_oof = X_arr[oof_idx]

            # ── RF ──
            rf = create_random_forest(n_features=n_features)
            rf.fit(X_fold_train, y_fold_train)
            rf_oof[oof_idx] = rf.predict(X_fold_oof)
            self.rf_models.append(rf)
            fold_rf_r2 = r2_score(y_arr[oof_idx], rf_oof[oof_idx])
            print(f"      RF  OOF R² = {fold_rf_r2:.4f}")

            # ── NN ──
            if not self.skip_nn:
                nn = NeuralNetWrapper(
                    input_dim=n_features,
                    embedding_dim=self.embedding_dim,
                    epochs=self.nn_epochs,
                    batch_size=256,
                )
                # Use a portion of fold train as NN validation
                val_split = int(0.1 * len(X_fold_train))
                nn.fit(
                    X_fold_train[val_split:], y_fold_train[val_split:],
                    X_val=X_fold_train[:val_split], y_val=y_fold_train[:val_split],
                )
                nn_oof[oof_idx] = nn.extract_embedding(X_fold_oof)
                self.nn_models.append(nn)

                nn_pred = nn.predict(X_fold_oof)
                fold_nn_r2 = r2_score(y_arr[oof_idx], nn_pred)
                print(f"      NN  OOF R² = {fold_nn_r2:.4f}")

        # OOF metrics
        rf_oof_r2 = r2_score(y_arr, rf_oof)
        self.stage1_metrics["rf_oof_r2"] = rf_oof_r2
        self.stage1_metrics["rf_oof_mae"] = mean_absolute_error(y_arr, rf_oof)
        print(f"\n    ✓ RF  overall OOF R² = {rf_oof_r2:.4f}")

        if not self.skip_nn:
            # NN OOF predictions (average across fold models)
            nn_oof_preds = np.zeros(n_samples)
            for fold_idx, (_, oof_idx) in enumerate(kf.split(X_arr)):
                nn_oof_preds[oof_idx] = self.nn_models[fold_idx].predict(X_arr[oof_idx])
            nn_oof_r2 = r2_score(y_arr, nn_oof_preds)
            self.stage1_metrics["nn_oof_r2"] = nn_oof_r2
            print(f"    ✓ NN  overall OOF R² = {nn_oof_r2:.4f}")

        stage1_time = time.time() - t0
        self.stage1_metrics["stage1_time_sec"] = stage1_time
        print(f"    ✓ Stage 1 time: {stage1_time:.1f}s")

        # ── Stage 2: Meta-Learner Training ───────────────────────
        print("\n  ── Stage 2: Meta-Learner Training ──")
        t1 = time.time()

        meta_train = self._build_meta_matrix(rf_oof, nn_oof)
        meta_dim = meta_train.shape[1]
        print(f"    Meta-matrix shape: {meta_train.shape}  ← THIS is the fix (was {n_features + meta_dim})")

        # ── XGBoost Judge (with tighter regularization for small meta-matrix) ──
        self.xgb_judge = XGBRegressor(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=4,           # Shallower than before (was 8)
            min_child_weight=5,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=1.0,         # Stronger L1 regularization
            reg_lambda=2.0,        # Stronger L2 regularization
            tree_method="exact",
            device="cpu",
            random_state=42,
            verbosity=0,
            n_jobs=1,
        )
        self.xgb_judge.fit(meta_train, y_arr)
        xgb_train_pred = self.xgb_judge.predict(meta_train)
        xgb_train_r2 = r2_score(y_arr, xgb_train_pred)
        print(f"    XGBoost Judge train R² = {xgb_train_r2:.4f}")

        # ── Ridge Judge (simpler baseline) ──
        self.ridge_judge = RidgeCV(alphas=[0.01, 0.1, 1.0, 10.0, 100.0])
        self.ridge_judge.fit(meta_train, y_arr)
        ridge_train_pred = self.ridge_judge.predict(meta_train)
        ridge_train_r2 = r2_score(y_arr, ridge_train_pred)
        print(f"    Ridge Judge train R²   = {ridge_train_r2:.4f} (alpha={self.ridge_judge.alpha_:.2f})")

        # ── Validation metrics ──
        if X_val is not None and y_val is not None:
            y_val_arr = y_val.values.ravel() if hasattr(y_val, "values") else np.ravel(y_val)

            # Need Stage 1 predictions on val set — retrain on full train first
            self._train_final_stage1(X_arr, y_arr, n_features)

            meta_val = self._predict_meta(X_val)

            xgb_val_pred = self.xgb_judge.predict(meta_val)
            ridge_val_pred = self.ridge_judge.predict(meta_val)

            self.stage2_metrics = {
                "xgb_val_r2": float(r2_score(y_val_arr, xgb_val_pred)),
                "xgb_val_mae": float(mean_absolute_error(y_val_arr, xgb_val_pred)),
                "xgb_val_rmse": float(np.sqrt(mean_squared_error(y_val_arr, xgb_val_pred))),
                "ridge_val_r2": float(r2_score(y_val_arr, ridge_val_pred)),
                "ridge_val_mae": float(mean_absolute_error(y_val_arr, ridge_val_pred)),
                "ridge_val_rmse": float(np.sqrt(mean_squared_error(y_val_arr, ridge_val_pred))),
                "ridge_alpha": float(self.ridge_judge.alpha_),
                "meta_matrix_dim": meta_dim,
            }

            print(f"\n    ┌─── STAGE 2 VALIDATION ───────────────────────┐")
            print(f"    │  XGBoost Judge:                                │")
            print(f"    │    Val R²  = {self.stage2_metrics['xgb_val_r2']:.4f}                          │")
            print(f"    │    Val MAE = {self.stage2_metrics['xgb_val_mae']:.2f} K                         │")
            print(f"    │  Ridge Judge:                                  │")
            print(f"    │    Val R²  = {self.stage2_metrics['ridge_val_r2']:.4f}                          │")
            print(f"    │    Val MAE = {self.stage2_metrics['ridge_val_mae']:.2f} K                         │")
            print(f"    └────────────────────────────────────────────────┘")
        else:
            # Still train final Stage 1 models
            self._train_final_stage1(X_arr, y_arr, n_features)

        stage2_time = time.time() - t1
        self.stage2_metrics["stage2_time_sec"] = stage2_time
        print(f"    ✓ Stage 2 time: {stage2_time:.1f}s")

        return self

    def _train_final_stage1(self, X_arr, y_arr, n_features):
        """Retrain Stage 1 models on full training set for inference."""
        print("\n    Retraining Stage 1 on full training set for inference...")

        # RF final
        self.rf_final = create_random_forest(n_features=n_features)
        self.rf_final.fit(X_arr, y_arr)

        # NN final
        if not self.skip_nn:
            self.nn_final = NeuralNetWrapper(
                input_dim=n_features,
                embedding_dim=self.embedding_dim,
                epochs=self.nn_epochs,
                batch_size=256,
            )
            val_split = int(0.1 * len(X_arr))
            self.nn_final.fit(
                X_arr[val_split:], y_arr[val_split:],
                X_val=X_arr[:val_split], y_val=y_arr[:val_split],
            )

    def _predict_meta(self, X):
        """Generate meta-matrix for new data using final Stage 1 models."""
        X_arr = X.values if hasattr(X, "values") else np.array(X)

        rf_pred = self.rf_final.predict(X_arr)
        nn_embed = None
        if not self.skip_nn and self.nn_final is not None:
            nn_embed = self.nn_final.extract_embedding(X_arr)

        return self._build_meta_matrix(rf_pred, nn_embed)

    def predict(self, X, judge="xgb"):
        """
        Predict Tc using the full stacking pipeline.

        Args:
            X: Input features
            judge: Which meta-learner to use ("xgb" or "ridge")

        Returns:
            np.ndarray of predictions
        """
        meta = self._predict_meta(X)
        if judge == "ridge":
            return self.ridge_judge.predict(meta)
        return self.xgb_judge.predict(meta)

    def get_feature_importance(self):
        """Get XGBoost judge feature importance on meta-features."""
        if self.xgb_judge is None:
            return {}
        imp = self.xgb_judge.feature_importances_
        names = ["rf_prediction"] + [f"nn_embed_{i}" for i in range(self.embedding_dim)]
        if self.skip_nn:
            names = ["rf_prediction"]
        return dict(sorted(zip(names, imp), key=lambda x: -x[1]))

    def save(self, output_dir="results/models"):
        """Save pipeline state and metrics."""
        os.makedirs(output_dir, exist_ok=True)

        import joblib
        if self.rf_final is not None:
            joblib.dump(self.rf_final, os.path.join(output_dir, "rf_final.pkl"))
        if self.xgb_judge is not None:
            joblib.dump(self.xgb_judge, os.path.join(output_dir, "xgb_judge.pkl"))
        if self.ridge_judge is not None:
            joblib.dump(self.ridge_judge, os.path.join(output_dir, "ridge_judge.pkl"))
        if self.nn_final is not None:
            import torch
            torch.save(self.nn_final.model.state_dict(),
                       os.path.join(output_dir, "nn_final.pt"))

        metrics = {
            "stage1": self.stage1_metrics,
            "stage2": self.stage2_metrics,
        }
        with open(os.path.join(output_dir, "pipeline_metrics.json"), "w") as f:
            json.dump(metrics, f, indent=2, default=str)

        print(f"    ✓ Pipeline saved to {output_dir}/")

    def leakage_diagnostic(self, X_train, y_train):
        """Check for data leakage by comparing train vs OOF performance."""
        X_arr = X_train.values if hasattr(X_train, "values") else np.array(X_train)
        y_arr = y_train.values.ravel() if hasattr(y_train, "values") else np.ravel(y_train)

        meta = self._predict_meta(X_train)
        train_pred = self.xgb_judge.predict(meta)
        train_r2 = r2_score(y_arr, train_pred)

        # Compare with OOF R²
        rf_oof_r2 = self.stage1_metrics.get("rf_oof_r2", 0)

        gap = train_r2 - rf_oof_r2
        risk = "LOW" if gap < 0.05 else "MEDIUM" if gap < 0.10 else "HIGH"

        diagnostic = {
            "train_r2_judge": float(train_r2),
            "oof_r2_rf": float(rf_oof_r2),
            "gap": float(gap),
            "leakage_risk": risk,
            "meta_matrix_dim": int(meta.shape[1]),
        }

        print(f"\n  ┌─── LEAKAGE DIAGNOSTIC ──────────────────────────┐")
        print(f"  │  Judge train R²:   {train_r2:.4f}                        │")
        print(f"  │  RF OOF R²:        {rf_oof_r2:.4f}                        │")
        print(f"  │  Gap:              {gap:.4f}                        │")
        print(f"  │  Risk:             {risk:8s}                       │")
        print(f"  └────────────────────────────────────────────────┘")

        return diagnostic
