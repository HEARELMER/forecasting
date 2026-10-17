"""
metrics.py - Funciones de evaluación de pronóstico conforme a Sci Rep 2024
"""

import numpy as np

def calculate_metrics(y_true, y_pred, y_train=None, y_naive_pred=None):
    """
    Calcula RMSE, MAE, sMAPE, MASE, Quantile Loss (q=0.5) y % superando a Last Value.
    
    y_true: array-like con valores reales de prueba
    y_pred: array-like con valores predichos por el modelo
    y_train: array-like con valores reales de entrenamiento (para el denominador de MASE)
    y_naive_pred: array-like con predicciones del Last Value en prueba (para % Beat Naive)
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    n = len(y_true)
    
    if n == 0:
        return {}
        
    errors = y_pred - y_true
    abs_errors = np.abs(errors)
    
    # 1. RMSE
    rmse = np.sqrt(np.mean(errors ** 2))
    
    # 2. MAE
    mae = np.mean(abs_errors)
    
    # 3. sMAPE (%)
    denom_smape = (np.abs(y_true) + np.abs(y_pred))
    # Evitar división por cero
    mask_nz = denom_smape > 1e-8
    if np.sum(mask_nz) > 0:
        smape = np.mean(200.0 * abs_errors[mask_nz] / denom_smape[mask_nz])
    else:
        smape = 0.0
        
    # 4. MASE
    if y_train is not None and len(y_train) > 1:
        y_train = np.asarray(y_train, dtype=float)
        mase_denom = np.mean(np.abs(np.diff(y_train)))
        mase = mae / mase_denom if mase_denom > 1e-8 else np.nan
    else:
        mase = np.nan
        
    # 5. Quantile Loss (q = 0.5)
    # pinball loss: max(q * (y - y_hat), (1 - q) * (y_hat - y))
    # Para q = 0.5, equivale a 0.5 * MAE
    q = 0.5
    qloss = np.mean(np.maximum(q * (-errors), (1.0 - q) * errors))
    
    # 6. % de pasos en que supera a Last Value
    if y_naive_pred is not None:
        y_naive_pred = np.asarray(y_naive_pred, dtype=float)
        naive_abs_errors = np.abs(y_naive_pred - y_true)
        # Gana si el error absoluto del modelo es estrictamente menor
        pct_beat = np.mean(abs_errors < naive_abs_errors) * 100.0
    else:
        pct_beat = np.nan
        
    return {
        "RMSE": round(float(rmse), 4),
        "MAE": round(float(mae), 4),
        "sMAPE": round(float(smape), 2),
        "MASE": round(float(mase), 4),
        "QuantileLoss_q50": round(float(qloss), 4),
        "Pct_Beat_Naive": round(float(pct_beat), 1) if not np.isnan(pct_beat) else np.nan
    }
