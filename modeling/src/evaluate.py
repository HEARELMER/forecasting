"""
evaluate.py - Ejecución de Protocolos A (90/10) y B (Origen móvil) y cálculo de métricas.
"""

import time
import sys
from pathlib import Path

BASE = Path("/home/hearelmer/Desktop/V-III/md")
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from statsmodels.tsa.arima.model import ARIMA

from modeling.src.features import build_feature_matrix
from modeling.src.models import (
    LastValueBaseline,
    SeasonalNaiveBaseline,
    AutoARIMABaseline,
    SklearnLinearModel,
    SklearnRidgeModel,
    XGBoostForecaster,
    PyTorchGRUForecaster
)
from modeling.src.metrics import calculate_metrics

SEEDS = [42, 101, 2024, 7, 99]

def run_protocol_a(df_data, lookback=12, horizon=1, feature_set="set_c_completa", target_col="precio", test_size=13):
    """
    Protocolo A: Partición cronológica 90/10 (~13 meses finales como test).
    MinMax scaler ajustado exclusivamente en entrenamiento.
    """
    X, y, meta = build_feature_matrix(df_data, lookback=lookback, horizon=horizon, feature_set=feature_set, target_col=target_col)
    n_samples = len(X)
    train_size = n_samples - test_size
    
    # Train / Test split
    X_train_full = X.iloc[:train_size].copy()
    y_train_full = y[:train_size]
    X_test = X.iloc[train_size:].copy()
    y_test = y[train_size:]
    meta_test = meta.iloc[train_size:].copy()
    
    # Inner validation: últimos 12 meses de train_size
    val_size = min(12, train_size // 4)
    train_inner_size = train_size - val_size
    
    X_train_inner = X_train_full.iloc[:train_inner_size].copy()
    y_train_inner = y_train_full[:train_inner_size]
    X_val = X_train_full.iloc[train_inner_size:].copy()
    y_val = y_train_full[train_inner_size:]
    
    # Chequeo de escalado Min-Max global sobre X_train_full e y_train_full
    scaler_x = MinMaxScaler()
    scaler_y = MinMaxScaler()
    scaler_x.fit(X_train_full)
    scaler_y.fit(y_train_full.reshape(-1, 1))
    
    X_test_scaled = scaler_x.transform(X_test)
    y_test_scaled = scaler_y.transform(y_test.reshape(-1, 1)).flatten()
    
    pts_out_x = int(np.sum((X_test_scaled < 0.0) | (X_test_scaled > 1.0)))
    pts_out_y = int(np.sum((y_test_scaled < 0.0) | (y_test_scaled > 1.0)))
    
    # Predicción Naive como referencia para MASE y % Beat
    naive_mod = LastValueBaseline()
    naive_preds = naive_mod.predict(X_test)
    
    results = []
    predictions_dict = {
        "fecha_target": meta_test["target_date"].dt.strftime("%Y-%m-%d").values,
        "y_real": y_test,
        "LastValue_Naive": naive_preds
    }
    
    # 1. Last Value
    m_naive = calculate_metrics(y_test, naive_preds, y_train=y_train_full, y_naive_pred=naive_preds)
    results.append({
        "Protocolo": "A_90_10",
        "Modelo": "LastValue_Naive",
        "Feature_Set": feature_set,
        "Lookback": lookback,
        **m_naive,
        "Pts_Outside_MinMax": pts_out_y,
        "Notas": "Línea base repetitiva t"
    })
    
    # 2. Seasonal Naive
    snaive_mod = SeasonalNaiveBaseline()
    snaive_preds = snaive_mod.predict(X_test)
    predictions_dict["SeasonalNaive_12"] = snaive_preds
    m_snaive = calculate_metrics(y_test, snaive_preds, y_train=y_train_full, y_naive_pred=naive_preds)
    results.append({
        "Protocolo": "A_90_10",
        "Modelo": "SeasonalNaive_12",
        "Feature_Set": feature_set,
        "Lookback": lookback,
        **m_snaive,
        "Pts_Outside_MinMax": pts_out_y,
        "Notas": "Línea base rezago 12"
    })
    
    # 3. ARIMA / ARIMAX
    use_exog = (feature_set != "set_a_solo_precio")
    exog_col = "produccion" if use_exog else None
    
    # Ajuste en histórico hasta train_size
    price_history = df_data.iloc[:df_data[df_data["fecha"] == meta_test["origin_date"].iloc[0]].index[0] + 1][target_col].values
    exog_history = df_data.iloc[:df_data[df_data["fecha"] == meta_test["origin_date"].iloc[0]].index[0] + 1][exog_col].values if use_exog else None
    
    arima_mod = AutoARIMABaseline(use_exog=use_exog)
    arima_mod.fit(price_history, exog_history)
    
    # Predecir paso a paso en test
    arima_preds = []
    cur_p_hist = list(price_history)
    cur_e_hist = list(exog_history) if use_exog else None
    
    for i in range(len(y_test)):
        orig_dt = meta_test["origin_date"].iloc[i]
        next_ex = df_data.loc[df_data["fecha"] == orig_dt, exog_col].values[0] if use_exog else None
        
        # Ajustar modelo en ventana disponible
        mod_step = ARIMA(cur_p_hist, order=arima_mod.best_order, exog=cur_e_hist)
        res_step = mod_step.fit()
        fc = res_step.forecast(steps=1, exog=[next_ex] if use_exog else None)
        pred_val = float(fc[0])
        arima_preds.append(pred_val)
        
        # Actualizar historial
        cur_p_hist.append(y_test[i])
        if use_exog:
            cur_e_hist.append(next_ex)
            
    arima_preds = np.array(arima_preds)
    arima_name = "ARIMAX" if use_exog else "ARIMA"
    predictions_dict[arima_name] = arima_preds
    m_arima = calculate_metrics(y_test, arima_preds, y_train=y_train_full, y_naive_pred=naive_preds)
    results.append({
        "Protocolo": "A_90_10",
        "Modelo": arima_name,
        "Feature_Set": feature_set,
        "Lookback": lookback,
        **m_arima,
        "Pts_Outside_MinMax": 0,
        "Notas": f"Orden óptimo AIC: {arima_mod.best_order}"
    })
    
    # 4. Regresión Lineal Múltiple
    ols = SklearnLinearModel()
    ols.fit(X_train_full, y_train_full)
    ols_preds = ols.predict(X_test)
    predictions_dict["LinearRegression"] = ols_preds
    m_ols = calculate_metrics(y_test, ols_preds, y_train=y_train_full, y_naive_pred=naive_preds)
    results.append({
        "Protocolo": "A_90_10",
        "Modelo": "LinearRegression",
        "Feature_Set": feature_set,
        "Lookback": lookback,
        **m_ols,
        "Pts_Outside_MinMax": pts_out_x,
        "Notas": "OLS estándar"
    })
    
    # 5. Ridge Regression
    ridge = SklearnRidgeModel()
    ridge.tune_and_fit(X_train_inner.values, y_train_inner, X_val.values, y_val)
    ridge_preds = ridge.predict(X_test.values)
    predictions_dict["Ridge"] = ridge_preds
    m_ridge = calculate_metrics(y_test, ridge_preds, y_train=y_train_full, y_naive_pred=naive_preds)
    results.append({
        "Protocolo": "A_90_10",
        "Modelo": "Ridge",
        "Feature_Set": feature_set,
        "Lookback": lookback,
        **m_ridge,
        "Pts_Outside_MinMax": pts_out_x,
        "Notas": f"Alpha óptimo: {ridge.best_alpha}"
    })
    
    # 6. XGBoost
    xgb_mod = XGBoostForecaster(seed=42)
    xgb_mod.tune_and_fit(X_train_inner.values, y_train_inner, X_val.values, y_val, n_iter=20)
    xgb_preds = xgb_mod.predict(X_test.values)
    predictions_dict["XGBoost"] = xgb_preds
    m_xgb = calculate_metrics(y_test, xgb_preds, y_train=y_train_full, y_naive_pred=naive_preds)
    results.append({
        "Protocolo": "A_90_10",
        "Modelo": "XGBoost",
        "Feature_Set": feature_set,
        "Lookback": lookback,
        **m_xgb,
        "Pts_Outside_MinMax": pts_out_x,
        "Notas": f"Params: n_est={xgb_mod.best_params['n_estimators']}, lr={xgb_mod.best_params['learning_rate']}, depth={xgb_mod.best_params['max_depth']}"
    })
    
    # 7. PyTorch GRU (5 Semillas)
    gru_preds_all = []
    gru_metrics_list = []
    gru_outside_pts = []
    
    for seed in SEEDS:
        gru = PyTorchGRUForecaster(hidden_dim=32, seed=seed, epochs=100, lr=0.01)
        gru.fit_with_validation(X_train_inner.values, y_train_inner, X_val.values, y_val, lookback=lookback)
        preds_s = gru.predict(X_test.values)
        gru_preds_all.append(preds_s)
        gru_outside_pts.append(gru.pts_outside_scaling)
        m_s = calculate_metrics(y_test, preds_s, y_train=y_train_full, y_naive_pred=naive_preds)
        gru_metrics_list.append(m_s)
        
    gru_preds_mean = np.mean(gru_preds_all, axis=0)
    predictions_dict["PyTorch_GRU_mean"] = gru_preds_mean
    
    # Promedios y desviaciones
    avg_rmse = np.mean([m["RMSE"] for m in gru_metrics_list])
    std_rmse = np.std([m["RMSE"] for m in gru_metrics_list])
    avg_mae = np.mean([m["MAE"] for m in gru_metrics_list])
    std_mae = np.std([m["MAE"] for m in gru_metrics_list])
    avg_smape = np.mean([m["sMAPE"] for m in gru_metrics_list])
    std_smape = np.std([m["sMAPE"] for m in gru_metrics_list])
    avg_mase = np.mean([m["MASE"] for m in gru_metrics_list])
    std_mase = np.std([m["MASE"] for m in gru_metrics_list])
    avg_qloss = np.mean([m["QuantileLoss_q50"] for m in gru_metrics_list])
    avg_beat = np.mean([m["Pct_Beat_Naive"] for m in gru_metrics_list])
    
    results.append({
        "Protocolo": "A_90_10",
        "Modelo": "PyTorch_GRU",
        "Feature_Set": feature_set,
        "Lookback": lookback,
        "RMSE": f"{avg_rmse:.4f} ± {std_rmse:.4f}",
        "MAE": f"{avg_mae:.4f} ± {std_mae:.4f}",
        "sMAPE": f"{avg_smape:.2f} ± {std_smape:.2f}",
        "MASE": f"{avg_mase:.4f} ± {std_mase:.4f}",
        "QuantileLoss_q50": f"{avg_qloss:.4f}",
        "Pct_Beat_Naive": f"{avg_beat:.1f}%",
        "Pts_Outside_MinMax": int(np.mean(gru_outside_pts)),
        "Notas": f"Media y std sobre 5 semillas: {SEEDS}. MinMax ajustado solo en train."
    })
    
    return results, pd.DataFrame(predictions_dict), pts_out_y

def run_protocol_b(df_data, lookback=12, horizon=1, feature_set="set_c_completa", target_col="precio", initial_train=72):
    """
    Protocolo B: Origen móvil / expanding window.
    Comienza con initial_train (72 meses) y pronostica 1 mes adelante en cada paso.
    Reentrena clásicos en cada paso; Deep Learning cada 3 pasos.
    """
    X, y, meta = build_feature_matrix(df_data, lookback=lookback, horizon=horizon, feature_set=feature_set, target_col=target_col)
    n_samples = len(X)
    
    n_steps = n_samples - initial_train
    
    naive_preds = []
    snaive_preds = []
    ridge_preds = []
    xgb_preds = []
    gru_preds = []
    y_true_rolling = []
    dates_rolling = []
    
    # Modelos persistentes
    ridge_mod = SklearnRidgeModel()
    xgb_mod = XGBoostForecaster(seed=42)
    cached_gru = None
    
    for step in range(n_steps):
        cur_train_idx = initial_train + step
        X_cur_train = X.iloc[:cur_train_idx].values
        y_cur_train = y[:cur_train_idx]
        X_next = X.iloc[cur_train_idx:cur_train_idx+1].values
        y_next = y[cur_train_idx]
        
        y_true_rolling.append(y_next)
        dates_rolling.append(meta.iloc[cur_train_idx]["target_date"])
        
        # 1. Naive
        naive_val = X.iloc[cur_train_idx]["precio_lag_0"]
        naive_preds.append(naive_val)
        
        # 2. Seasonal Naive
        snaive_val = X.iloc[cur_train_idx]["precio_lag_11"] if "precio_lag_11" in X.columns else naive_val
        snaive_preds.append(snaive_val)
        
        # 3. Ridge (reentrenado en cada paso)
        val_w = 12
        ridge_mod.tune_and_fit(X_cur_train[:-val_w], y_cur_train[:-val_w], X_cur_train[-val_w:], y_cur_train[-val_w:])
        ridge_preds.append(float(ridge_mod.predict(X_next)[0]))
        
        # 4. XGBoost (reentrenado en cada paso)
        xgb_mod.tune_and_fit(X_cur_train[:-val_w], y_cur_train[:-val_w], X_cur_train[-val_w:], y_cur_train[-val_w:], n_iter=10)
        xgb_preds.append(float(xgb_mod.predict(X_next)[0]))
        
        # 5. GRU (reentrenada cada 3 pasos para optimizar tiempo de CPU)
        if step % 3 == 0 or cached_gru is None:
            # Entrenar promedio de 3 semillas para rapidez en origen móvil
            seed_preds_step = []
            for s in [42, 101, 2024]:
                gru_m = PyTorchGRUForecaster(hidden_dim=32, seed=s, epochs=60, lr=0.01)
                gru_m.fit_with_validation(X_cur_train[:-val_w], y_cur_train[:-val_w], X_cur_train[-val_w:], y_cur_train[-val_w:], lookback=lookback)
                seed_preds_step.append(float(gru_m.predict(X_next)[0]))
            cached_gru = gru_m
            gru_preds.append(float(np.mean(seed_preds_step)))
        else:
            gru_preds.append(float(cached_gru.predict(X_next)[0]))
            
    y_true_arr = np.array(y_true_rolling)
    y_naive_arr = np.array(naive_preds)
    
    models_rolling = {
        "LastValue_Naive": y_naive_arr,
        "SeasonalNaive_12": np.array(snaive_preds),
        "Ridge": np.array(ridge_preds),
        "XGBoost": np.array(xgb_preds),
        "PyTorch_GRU": np.array(gru_preds)
    }
    
    results = []
    for m_name, preds_arr in models_rolling.items():
        m_calc = calculate_metrics(y_true_arr, preds_arr, y_train=y[:initial_train], y_naive_pred=y_naive_arr)
        results.append({
            "Protocolo": "B_Origen_Movil",
            "Modelo": m_name,
            "Feature_Set": feature_set,
            "Lookback": lookback,
            **m_calc,
            "Pts_Outside_MinMax": 0,
            "Notas": f"Expanding window desde T0={initial_train} meses ({n_steps} pasos de pronóstico)."
        })
        
    pred_df = pd.DataFrame({
        "fecha_target": pd.to_datetime(dates_rolling).strftime("%Y-%m-%d"),
        "y_real": y_true_arr,
        **models_rolling
    })
    
    return results, pred_df
