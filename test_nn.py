import sys
import os
import torch
import numpy as np
from sklearn.metrics import r2_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_loader import load_and_prepare
from src.feature_engineering import engineer_splits
from src.models import NeuralNetWrapper

print("Loading data...")
splits, feature_names, dataset_info = load_and_prepare()

print("Engineering features...")
# Skip matminer for speed
from src.matminer_features import compute_manual_composition_features
mm_dict = {}
for name, (X, y) in splits.items():
    mm_dict[name] = compute_manual_composition_features(X)

eng_splits, scaler, feature_info = engineer_splits(splits, matminer_features_dict=mm_dict)

X_train, y_train = eng_splits["train"]
X_val, y_val = eng_splits["val"]

print(f"X_train shape: {X_train.shape}, y_train shape: {y_train.shape}")
from sklearn.preprocessing import StandardScaler

scaler_y = StandardScaler()
y_train_scaled = scaler_y.fit_transform(y_train.values if hasattr(y_train, 'values') else y_train)
y_val_scaled = scaler_y.transform(y_val.values if hasattr(y_val, 'values') else y_val)

print("Training NN...")
nn = NeuralNetWrapper(input_dim=X_train.shape[1], epochs=50, lr=1e-4)
# Hack to bypass OneCycleLR in the test script:
import torch
# We will temporarily mock the OneCycleLR in the wrapper
original_fit = nn.fit
def custom_fit(self, X, y, X_val, y_val):
    from sklearn.preprocessing import StandardScaler
    self.scaler_y = StandardScaler()
    y_s = self.scaler_y.fit_transform(y.values.reshape(-1,1) if hasattr(y,'values') else y.reshape(-1,1)).ravel()
    y_v_s = self.scaler_y.transform(y_val.values.reshape(-1,1) if hasattr(y_val,'values') else y_val.reshape(-1,1)).ravel()
    
    X_t = torch.FloatTensor(X.values if hasattr(X, "values") else X).to(self.device)
    y_t = torch.FloatTensor(y_s).to(self.device)
    X_v = torch.FloatTensor(X_val.values if hasattr(X_val, "values") else X_val).to(self.device)
    y_v = torch.FloatTensor(y_v_s).to(self.device)
    
    class SimpleMLP(torch.nn.Module):
        def __init__(self, input_dim):
            super().__init__()
            self.net = torch.nn.Sequential(
                torch.nn.Linear(input_dim, 256),
                torch.nn.ReLU(),
                torch.nn.Linear(256, 128),
                torch.nn.ReLU(),
                torch.nn.Linear(128, 32),
                torch.nn.ReLU(),
                torch.nn.Linear(32, 1)
            )
        def forward(self, x):
            return self.net(x)
    
    self.model = SimpleMLP(self.input_dim).to(self.device)
    optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)
    dataset = torch.utils.data.TensorDataset(X_t, y_t)
    loader = torch.utils.data.DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
    criterion = torch.nn.MSELoss()
    
    for epoch in range(self.epochs):
        self.model.train()
        for batch_X, batch_y in loader:
            optimizer.zero_grad()
            pred = self.model(batch_X).squeeze()
            loss = criterion(pred, batch_y)
            loss.backward()
            optimizer.step()
        
        self.model.eval()
        with torch.no_grad():
            val_pred = self.model(X_v).squeeze()
            val_loss = criterion(val_pred, y_v).item()
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}: Val Loss {val_loss:.4f}")

import types
nn.fit = types.MethodType(custom_fit, nn)
nn.fit(X_train, y_train, X_val, y_val)

train_pred = scaler_y.inverse_transform(nn.predict(X_train).reshape(-1, 1)).ravel()
val_pred = scaler_y.inverse_transform(nn.predict(X_val).reshape(-1, 1)).ravel()

print(f"Train R2: {r2_score(y_train, train_pred):.4f}")
print(f"Val R2: {r2_score(y_val, val_pred):.4f}")
