"""
Models Module
=============
Three ML model architectures for predicting superconductor Tc:
  1. Random Forest (baseline, interpretable)
  2. XGBoost (gradient boosting, best tabular performance)
  3. Neural Network (PyTorch, deep learning)
"""

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor


# ═══════════════════════════════════════════════════════════════
# 1. RANDOM FOREST
# ═══════════════════════════════════════════════════════════════

def create_random_forest(n_features=None):
    """Create Random Forest with optimized hyperparameters."""
    return RandomForestRegressor(
        n_estimators=500,
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=3,
        max_features="sqrt",
        n_jobs=-1,
        random_state=42,
        verbose=0,
    )


# ═══════════════════════════════════════════════════════════════
# 2. XGBOOST
# ═══════════════════════════════════════════════════════════════

def create_xgboost(n_features=None):
    """Create XGBoost with optimized hyperparameters (CPU only)."""
    return XGBRegressor(
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=8,
        min_child_weight=3,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        tree_method="hist",
        device="cpu",
        random_state=42,
        verbosity=0,
    )


# ═══════════════════════════════════════════════════════════════
# 3. NEURAL NETWORK (PyTorch)
# ═══════════════════════════════════════════════════════════════

class TransmonNet(nn.Module):
    """
    Deep neural network for Tc prediction.
    Architecture: Input → 256 → 128 → 64 → 32 → 1
    With BatchNorm and Dropout for regularization.
    """
    
    def __init__(self, input_dim):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),
            
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            
            nn.Linear(64, 32),
            nn.ReLU(),
            
            nn.Linear(32, 1),
        )
    
    def forward(self, x):
        return self.network(x)


class NeuralNetWrapper:
    """
    Sklearn-compatible wrapper for PyTorch neural network.
    Allows using the same train/evaluate pipeline as RF and XGBoost.
    """
    
    def __init__(self, input_dim, epochs=200, batch_size=256, lr=1e-3):
        self.input_dim = input_dim
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.device = torch.device("cpu")
        self.model = TransmonNet(input_dim).to(self.device)
        self.history = {"train_loss": [], "val_loss": []}
        self.feature_importances_ = None
    
    def fit(self, X, y, X_val=None, y_val=None):
        """Train the neural network."""
        # Convert to tensors
        X_t = torch.FloatTensor(X.values if hasattr(X, "values") else X).to(self.device)
        y_t = torch.FloatTensor(y.values.ravel() if hasattr(y, "values") else y.ravel()).to(self.device)
        
        has_val = X_val is not None and y_val is not None
        if has_val:
            X_v = torch.FloatTensor(X_val.values if hasattr(X_val, "values") else X_val).to(self.device)
            y_v = torch.FloatTensor(y_val.values.ravel() if hasattr(y_val, "values") else y_val.ravel()).to(self.device)
        
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.epochs)
        criterion = nn.MSELoss()
        
        dataset = torch.utils.data.TensorDataset(X_t, y_t)
        loader = torch.utils.data.DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
        
        best_val_loss = float("inf")
        patience = 20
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
            scheduler.step()
            
            # Validate
            if has_val:
                self.model.eval()
                with torch.no_grad():
                    val_pred = self.model(X_v).squeeze()
                    val_loss = criterion(val_pred, y_v).item()
                self.history["val_loss"].append(val_loss)
                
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
        return pred
    
    def _compute_feature_importance(self, X_t, y_t):
        """Compute gradient-based feature importance."""
        self.model.eval()
        X_t.requires_grad_(True)
        pred = self.model(X_t).squeeze()
        loss = nn.MSELoss()(pred, y_t)
        loss.backward()
        self.feature_importances_ = X_t.grad.abs().mean(dim=0).cpu().numpy()
        X_t.requires_grad_(False)


# ═══════════════════════════════════════════════════════════════
# MODEL REGISTRY
# ═══════════════════════════════════════════════════════════════

MODEL_REGISTRY = {
    "RandomForest": {
        "create": create_random_forest,
        "type": "sklearn",
        "description": "Ensemble of 500 decision trees (baseline)",
    },
    "XGBoost": {
        "create": create_xgboost,
        "type": "sklearn",
        "description": "Gradient boosting with 1000 estimators",
    },
    "NeuralNetwork": {
        "create": lambda n_features: NeuralNetWrapper(n_features, epochs=200, batch_size=256),
        "type": "pytorch",
        "description": "Deep network: 256→128→64→32→1 with BN+Dropout",
    },
}


def get_model(name, n_features):
    """Get a model by name from the registry."""
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {name}. Available: {list(MODEL_REGISTRY.keys())}")
    return MODEL_REGISTRY[name]["create"](n_features)
