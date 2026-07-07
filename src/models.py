"""
Models Module — Stacked Generalization Architecture
=====================================================
Three ML model architectures for the stacking pipeline:
  1. Random Forest — Stage 1 feature extractor (scalar Tc prediction)
  2. Neural Network — Stage 1 feature extractor (32-dim latent embedding)
  3. XGBoost — Stage 2 judge (final Tc prediction from meta-fusion matrix)

Architecture:
  Stage 1: NN + RF trained via OOF → generate embeddings + predictions
  Stage 2: XGBoost judge trained on meta-fusion matrix
"""

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
import pandas as pd


# ═══════════════════════════════════════════════════════════════
# 1. RANDOM FOREST (Stage 1 — Feature Extractor)
# ═══════════════════════════════════════════════════════════════

def create_random_forest(n_features=None, **kwargs):
    """Create Random Forest with default or custom hyperparameters."""
    defaults = dict(
        n_estimators=500,
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=3,
        max_features="sqrt",
        n_jobs=-1,
        random_state=42,
        verbose=0,
    )
    defaults.update(kwargs)
    return RandomForestRegressor(**defaults)


# ═══════════════════════════════════════════════════════════════
# 2. XGBOOST (Stage 2 — Judge)
# ═══════════════════════════════════════════════════════════════

def create_xgboost(n_features=None, **kwargs):
    """Create XGBoost judge with default or custom hyperparameters (CPU only)."""
    defaults = dict(
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=8,
        min_child_weight=3,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        tree_method="exact",
        device="cpu",
        random_state=42,
        verbosity=0,
        n_jobs=1,
    )
    defaults.update(kwargs)
    return XGBRegressor(**defaults)


# ═══════════════════════════════════════════════════════════════
# 3. NEURAL NETWORK (Stage 1 — Embedding Extractor)
# ═══════════════════════════════════════════════════════════════

class ResidualBlock(nn.Module):
    """Residual block with skip connection for better gradient flow."""

    def __init__(self, dim, dropout=0.2):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
        )
        self.activation = nn.SiLU()

    def forward(self, x):
        return self.activation(x + self.block(x))


class TransmonNetV2(nn.Module):
    """
    Deep neural network with residual connections for Tc prediction.
    Architecture: Input → 512 → 256 → 128 → 64 → 1

    The 32-dim embedding is extracted from `down3` output (64 → 32 internal)
    for use as learned features in the stacking pipeline.
    """

    def __init__(self, input_dim, embedding_dim=32):
        super().__init__()
        self.embedding_dim = embedding_dim

        self.input_proj = nn.Sequential(
            nn.BatchNorm1d(input_dim),
            nn.Linear(input_dim, 512),
            nn.BatchNorm1d(512),
            nn.SiLU(),
            nn.Dropout(0.3),
        )

        self.res_block1 = ResidualBlock(512, dropout=0.3)

        self.down1 = nn.Sequential(
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Dropout(0.2),
        )

        self.res_block2 = ResidualBlock(256, dropout=0.2)

        self.down2 = nn.Sequential(
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.Dropout(0.15),
        )

        # Embedding layer — this is what we extract for the meta-fusion matrix
        self.embedding_layer = nn.Sequential(
            nn.Linear(128, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
            nn.SiLU(),
        )

        self.head = nn.Linear(embedding_dim, 1)

    def forward(self, x):
        x = self.input_proj(x)
        x = self.res_block1(x)
        x = self.down1(x)
        x = self.res_block2(x)
        x = self.down2(x)
        x = self.embedding_layer(x)
        return self.head(x)

    def extract_embedding(self, x):
        """
        Forward pass up to the embedding layer (before the prediction head).

        Returns:
            Tensor of shape (batch_size, embedding_dim) — the learned
            representation that captures non-linear feature interactions.
        """
        x = self.input_proj(x)
        x = self.res_block1(x)
        x = self.down1(x)
        x = self.res_block2(x)
        x = self.down2(x)
        x = self.embedding_layer(x)
        return x


class NeuralNetWrapper:
    """
    Sklearn-compatible wrapper for PyTorch neural network.
    Supports both prediction and embedding extraction for the stacking pipeline.

    Key methods:
      - fit(X, y): Train the neural network
      - predict(X): Predict Tc values
      - extract_embedding(X): Extract 32-dim latent embedding from penultimate layer
    """

    def __init__(self, input_dim, embedding_dim=32, epochs=300, batch_size=256, lr=1e-3):
        self.input_dim = input_dim
        self.embedding_dim = embedding_dim
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.device = torch.device("cpu")
        self.model = TransmonNetV2(input_dim, embedding_dim=embedding_dim).to(self.device)
        self.history = {"train_loss": [], "val_loss": []}
        self.feature_importances_ = None
        self.scaler_y = None

    def fit(self, X, y, X_val=None, y_val=None):
        """Train the neural network with early stopping."""
        from sklearn.preprocessing import StandardScaler
        self.scaler_y = StandardScaler()
        y_scaled = self.scaler_y.fit_transform(y.values.reshape(-1, 1) if hasattr(y, "values") else y.reshape(-1, 1)).ravel()

        # Convert to tensors
        X_t = torch.FloatTensor(X.values if hasattr(X, "values") else X).to(self.device)
        y_t = torch.FloatTensor(y_scaled).to(self.device)

        has_val = X_val is not None and y_val is not None
        if has_val:
            y_val_scaled = self.scaler_y.transform(y_val.values.reshape(-1, 1) if hasattr(y_val, "values") else y_val.reshape(-1, 1)).ravel()
            X_v = torch.FloatTensor(X_val.values if hasattr(X_val, "values") else X_val).to(self.device)
            y_v = torch.FloatTensor(y_val_scaled).to(self.device)

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-3, weight_decay=1e-4)

        dataset = torch.utils.data.TensorDataset(X_t, y_t)
        loader = torch.utils.data.DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)

        criterion = nn.MSELoss()

        best_val_loss = float("inf")
        patience = 30
        patience_counter = 0
        best_state = None

        for epoch in range(self.epochs):
            # Train
            self.model.train()
            epoch_loss = 0.0
            for batch_X, batch_y in loader:
                optimizer.zero_grad()
                pred = self.model(batch_X).squeeze()
                loss = criterion(pred, batch_y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                epoch_loss += loss.item() * len(batch_X)

            epoch_loss /= len(X_t)
            self.history["train_loss"].append(epoch_loss)

            # Validate
            if has_val:
                self.model.eval()
                with torch.no_grad():
                    val_pred = self.model(X_v).squeeze()
                    val_loss = criterion(val_pred, y_v).item()
                self.history["val_loss"].append(val_loss)
                scheduler.step(val_loss)

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
                    patience_counter = 0
                else:
                    patience_counter += 1

                if patience_counter >= patience:
                    print(f"  [NN] Early stopping at epoch {epoch+1}")
                    break

            if (epoch + 1) % 50 == 0:
                msg = f"  [NN] Epoch {epoch+1}/{self.epochs} — Train Loss: {epoch_loss:.4f}"
                if has_val:
                    msg += f" — Val Loss: {val_loss:.4f}"
                print(msg)

        if best_state is not None:
            self.model.load_state_dict(best_state)

        # Compute pseudo feature importance via gradient
        self._compute_feature_importance(X_t, y_t)

        return self

    def predict(self, X):
        """Predict Tc values."""
        self.model.eval()
        X_t = torch.FloatTensor(X.values if hasattr(X, "values") else X).to(self.device)
        with torch.no_grad():
            pred = self.model(X_t).squeeze().cpu().numpy()
        return self.scaler_y.inverse_transform(pred.reshape(-1, 1)).ravel()

    def extract_embedding(self, X):
        """
        Extract the learned embedding from the penultimate layer.

        This is the key method for the stacking pipeline — it returns the
        32-dim internal representation that the NN has learned, which
        captures non-linear interactions between input features.

        Args:
            X: Input features (DataFrame or ndarray)

        Returns:
            np.ndarray of shape (n_samples, embedding_dim)
        """
        self.model.eval()
        X_t = torch.FloatTensor(X.values if hasattr(X, "values") else X).to(self.device)

        embeddings = []
        # Process in batches to avoid OOM
        batch_size = self.batch_size
        with torch.no_grad():
            for i in range(0, len(X_t), batch_size):
                batch = X_t[i:i + batch_size]
                emb = self.model.extract_embedding(batch)
                embeddings.append(emb.cpu().numpy())

        return np.concatenate(embeddings, axis=0)

    def _compute_feature_importance(self, X_t, y_t):
        """Compute gradient-based feature importance."""
        self.model.eval()
        X_t = X_t.clone().detach().requires_grad_(True)
        pred = self.model(X_t).squeeze()
        loss = nn.MSELoss()(pred, y_t)
        loss.backward()
        self.feature_importances_ = X_t.grad.abs().mean(dim=0).cpu().numpy()


# ═══════════════════════════════════════════════════════════════
# MODEL REGISTRY
# ═══════════════════════════════════════════════════════════════

MODEL_REGISTRY = {
    "RandomForest": {
        "create": create_random_forest,
        "type": "sklearn",
        "stage": 1,
        "role": "Feature extractor (scalar Tc prediction)",
        "description": "Ensemble of 500 decision trees — OOF Tc predictions feed into XGBoost judge",
    },
    "XGBoost": {
        "create": create_xgboost,
        "type": "sklearn",
        "stage": 2,
        "role": "Judge (final predictor)",
        "description": "Gradient boosting judge — trained on meta-fusion matrix (raw features + NN embeddings + RF predictions)",
    },
    "NeuralNetwork": {
        "create": lambda n_features, **kw: NeuralNetWrapper(
            n_features, embedding_dim=kw.pop("embedding_dim", 32),
            epochs=300, batch_size=256
        ),
        "type": "pytorch",
        "stage": 1,
        "role": "Feature extractor (32-dim embedding)",
        "description": "Deep residual network — 32-dim latent embedding feeds into XGBoost judge",
    },
}


def get_model(name, n_features, tuned_params=None):
    """Get a model by name from the registry, optionally with tuned params."""
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {name}. Available: {list(MODEL_REGISTRY.keys())}")

    kwargs = tuned_params or {}
    return MODEL_REGISTRY[name]["create"](n_features, **kwargs)
