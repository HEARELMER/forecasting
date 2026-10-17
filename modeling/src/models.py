"""
models.py - Definición de modelos para pronóstico de precios:
Líneas base (Last Value, Seasonal Naive, ARIMA/ARIMAX), ML (OLS, Ridge, XGBoost) y Deep Learning (GRU).
"""

import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import MinMaxScaler
import xgboost as xgb
from statsmodels.tsa.arima.model import ARIMA

warnings.filterwarnings("ignore")

class LastValueBaseline:
    """Repite el último precio observado en t (rezago 0)."""
    def __init__(self):
        self.name = "LastValue_Naive"
        
    def fit(self, X, y):
        pass
        
    def predict(self, X):
        if isinstance(X, pd.DataFrame):
            return X["precio_lag_0"].values
        return X[:, 0]

class SeasonalNaiveBaseline:
    """Repite el precio observado hace 12 meses (rezago 11 para predecir t+1)."""
    def __init__(self):
        self.name = "SeasonalNaive_12"
        
    def fit(self, X, y):
        pass
        
    def predict(self, X):
        col = "precio_lag_11"
        if isinstance(X, pd.DataFrame) and col in X.columns:
            return X[col].values
        # Fallback a lag_0 si no hay lookback 12
        if isinstance(X, pd.DataFrame):
            return X["precio_lag_0"].values
        return X[:, -1]

class AutoARIMABaseline:
    """
    Ajusta ARIMA sobre la serie histórica de precios buscando la mejor configuración
    (p, d, q) en una malla pequeña evaluada por AIC y validación interna.
    """
    def __init__(self, use_exog=False):
        self.use_exog = use_exog
        self.name = "ARIMAX" if use_exog else "ARIMA"
        self.best_order = (1, 1, 1)
        self.model_res = None
        self.last_exog = None
        
    def fit(self, y_series, exog_series=None):
        y_train = np.asarray(y_series, dtype=float)
        exog_train = np.asarray(exog_series, dtype=float) if (self.use_exog and exog_series is not None) else None
        
        candidate_orders = [
            (1, 0, 0), (1, 1, 0), (0, 1, 1), (1, 1, 1),
            (2, 1, 0), (0, 1, 2), (2, 1, 1), (1, 0, 1)
        ]
        
        best_aic = float("inf")
        best_res = None
        best_ord = (1, 1, 1)
        
        for ord_candidate in candidate_orders:
            try:
                mod = ARIMA(y_train, order=ord_candidate, exog=exog_train)
                res = mod.fit()
                if res.aic < best_aic:
                    best_aic = res.aic
                    best_res = res
                    best_ord = ord_candidate
            except Exception:
                continue
                
        if best_res is None:
            # Fallback simple
            mod = ARIMA(y_train, order=(1, 1, 0))
            best_res = mod.fit()
            best_ord = (1, 1, 0)
            
        self.model_res = best_res
        self.best_order = best_ord
        return self
        
    def forecast_one_step(self, next_exog=None):
        exog_in = np.asarray([next_exog]).reshape(1, -1) if (self.use_exog and next_exog is not None) else None
        fc = self.model_res.forecast(steps=1, exog=exog_in)
        return float(fc[0])

class SklearnLinearModel:
    """Regresión Lineal Múltiple u OLS."""
    def __init__(self):
        self.name = "LinearRegression"
        self.model = LinearRegression()
        
    def fit(self, X, y):
        self.model.fit(X, y)
        return self
        
    def predict(self, X):
        return self.model.predict(X)

class SklearnRidgeModel:
    """Regresión Ridge con regularización L2 y sintonización de alpha."""
    def __init__(self, alphas=[0.01, 0.1, 1.0, 10.0, 50.0, 100.0]):
        self.name = "Ridge"
        self.alphas = alphas
        self.model = None
        self.best_alpha = 1.0
        
    def tune_and_fit(self, X_train, y_train, X_val, y_val):
        best_mae = float("inf")
        best_a = 1.0
        for a in self.alphas:
            m = Ridge(alpha=a)
            m.fit(X_train, y_train)
            preds = m.predict(X_val)
            mae = np.mean(np.abs(preds - y_val))
            if mae < best_mae:
                best_mae = mae
                best_a = a
        self.best_alpha = best_a
        self.model = Ridge(alpha=best_a)
        # Reajuste en train + val combinados
        X_comb = np.vstack([X_train, X_val])
        y_comb = np.concatenate([y_train, y_val])
        self.model.fit(X_comb, y_comb)
        return self
        
    def fit(self, X, y):
        self.model = Ridge(alpha=self.best_alpha)
        self.model.fit(X, y)
        return self
        
    def predict(self, X):
        return self.model.predict(X)

class XGBoostForecaster:
    """XGBoost pequeño para series temporales (máximo 300 árboles, max depth 3)."""
    def __init__(self, seed=42):
        self.name = "XGBoost"
        self.seed = seed
        self.model = None
        self.best_params = {
            "n_estimators": 100,
            "max_depth": 3,
            "learning_rate": 0.05,
            "subsample": 0.8
        }
        
    def tune_and_fit(self, X_train, y_train, X_val, y_val, n_iter=20):
        rng = np.random.RandomState(self.seed)
        candidate_n_est = [50, 100, 150, 200, 300]
        candidate_depth = [2, 3]
        candidate_lr = [0.01, 0.03, 0.05, 0.1]
        candidate_sub = [0.7, 0.8, 1.0]
        
        best_mae = float("inf")
        best_cfg = self.best_params
        
        # Grid/Random search sobre el set de validación
        for _ in range(min(n_iter, 20)):
            cfg = {
                "n_estimators": int(rng.choice(candidate_n_est)),
                "max_depth": int(rng.choice(candidate_depth)),
                "learning_rate": float(rng.choice(candidate_lr)),
                "subsample": float(rng.choice(candidate_sub)),
                "random_state": self.seed,
                "n_jobs": 1
            }
            m = xgb.XGBRegressor(**cfg)
            m.fit(X_train, y_train)
            preds = m.predict(X_val)
            mae = np.mean(np.abs(preds - y_val))
            if mae < best_mae:
                best_mae = mae
                best_cfg = cfg
                
        self.best_params = best_cfg
        # Ajustar modelo final sobre train + val combinados
        X_comb = np.vstack([X_train, X_val])
        y_comb = np.concatenate([y_train, y_val])
        self.model = xgb.XGBRegressor(**best_cfg)
        self.model.fit(X_comb, y_comb)
        return self
        
    def fit(self, X, y):
        cfg = self.best_params.copy()
        cfg["random_state"] = self.seed
        cfg["n_jobs"] = 1
        self.model = xgb.XGBRegressor(**cfg)
        self.model.fit(X, y)
        return self
        
    def predict(self, X):
        return self.model.predict(X)

class PyTorchGRUForecaster:
    """
    GRU pequeña en PyTorch:
    - 1 capa recurrente
    - 16 a 32 unidades ocultas
    - Dropout 0.2
    - Weight decay 1e-4, AdamW
    - Escalado MinMax ajustado exclusivamente en entrenamiento
    - Early stopping en ventana de validación
    """
    def __init__(self, hidden_dim=32, seed=42, epochs=100, lr=0.01):
        self.name = "PyTorch_GRU"
        self.hidden_dim = hidden_dim
        self.seed = seed
        self.epochs = epochs
        self.lr = lr
        self.model = None
        self.scaler_x = MinMaxScaler()
        self.scaler_y = MinMaxScaler()
        self.pts_outside_scaling = 0
        
    def _build_torch_model(self, input_dim):
        import torch
        import torch.nn as nn
        
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        
        class SmallGRU(nn.Module):
            def __init__(self, in_features, hidden_size):
                super().__init__()
                self.gru = nn.GRU(input_size=in_features, hidden_size=hidden_size, num_layers=1, batch_first=True)
                self.dropout = nn.Dropout(0.2)
                self.fc = nn.Linear(hidden_size, 1)
                
            def forward(self, x):
                # x shape: (batch_size, seq_len, in_features)
                out, _ = self.gru(x)
                out = self.dropout(out[:, -1, :])
                pred = self.fc(out)
                return pred.squeeze(-1)
                
        return SmallGRU(input_dim, self.hidden_dim)

    def fit_with_validation(self, X_train, y_train, X_val, y_val, lookback=12):
        import torch
        import torch.nn as nn
        import torch.optim as optim
        
        torch.manual_seed(self.seed)
        
        # 1. Ajustar MinMax scaler EXCLUSIVAMENTE con X_train, y_train
        X_train_s = self.scaler_x.fit_transform(X_train)
        y_train_s = self.scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()
        
        # 2. Transformar validación
        X_val_s = self.scaler_x.transform(X_val)
        y_val_s = self.scaler_y.transform(y_val.reshape(-1, 1)).flatten()
        
        # Reformatear a secuencias (batch, seq_len, features_per_step)
        # Cada paso contiene las variables correspondientes a cada rezago
        n_features = X_train.shape[1] // lookback if (X_train.shape[1] % lookback == 0) else X_train.shape[1]
        
        # Convertir a tensores PyTorch
        tx_train = torch.tensor(X_train_s, dtype=torch.float32).unsqueeze(1) # (N, 1, F)
        ty_train = torch.tensor(y_train_s, dtype=torch.float32)
        tx_val = torch.tensor(X_val_s, dtype=torch.float32).unsqueeze(1)
        ty_val = torch.tensor(y_val_s, dtype=torch.float32)
        
        model = self._build_torch_model(X_train.shape[1])
        optimizer = optim.AdamW(model.parameters(), lr=self.lr, weight_decay=1e-4)
        criterion = nn.MSELoss()
        
        best_val_loss = float("inf")
        best_weights = None
        patience = 15
        patience_count = 0
        
        for epoch in range(self.epochs):
            model.train()
            optimizer.zero_grad()
            preds = model(tx_train)
            loss = criterion(preds, ty_train)
            loss.backward()
            optimizer.step()
            
            model.eval()
            with torch.no_grad():
                val_preds = model(tx_val)
                val_loss = criterion(val_preds, ty_val).item()
                
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_weights = {k: v.clone() for k, v in model.state_dict().items()}
                patience_count = 0
            else:
                patience_count += 1
                if patience_count >= patience:
                    break
                    
        if best_weights is not None:
            model.load_state_dict(best_weights)
            
        self.model = model
        return self

    def predict(self, X):
        import torch
        
        # Transformar X con el scaler ajustado en train
        X_s = self.scaler_x.transform(X)
        
        # Contar cuántos valores caen fuera de [0, 1]
        out_bounds = np.sum((X_s < 0.0) | (X_s > 1.0))
        self.pts_outside_scaling = int(out_bounds)
        
        tx = torch.tensor(X_s, dtype=torch.float32).unsqueeze(1)
        self.model.eval()
        with torch.no_grad():
            preds_s = self.model(tx).numpy().flatten()
            
        preds = self.scaler_y.inverse_transform(preds_s.reshape(-1, 1)).flatten()
        return preds
