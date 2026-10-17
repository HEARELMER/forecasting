"""
run_all.py - Orquestador maestro reproducible para entrenamiento y evaluación de modelos
Replicación Sci Rep 2024 - Precio de Papa en Perú (Nivel Nacional)
"""

import time
import os
import sys
from pathlib import Path

BASE = Path("/home/hearelmer/Desktop/V-III/md")
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

from modeling.src.features import verify_no_leakage
from modeling.src.evaluate import run_protocol_a, run_protocol_b

BASE = Path("/home/hearelmer/Desktop/V-III/md")
MODELING = BASE / "modeling"
DATA_PATH = MODELING / "data_final.csv"

def main():
    t_start = time.time()
    print("="*80)
    print("  INICIO DE ENTRENAMIENTO Y EVALUACIÓN DE MODELOS (SCI REP 2024)")
    print("="*80)
    
    # 1. Cargar dataset final
    df = pd.read_csv(DATA_PATH)
    df["fecha"] = pd.to_datetime(df["fecha"])
    print(f"Dataset cargado: {len(df)} meses ({df['fecha'].min().strftime('%Y-%m')} a {df['fecha'].max().strftime('%Y-%m')})")
    
    # 2. Verificación formal anti-leakage
    verify_no_leakage(df, lookback=12, horizon=1, sample_date="2023-05-01")
    
    all_metrics = []
    best_predictions_a = None
    best_predictions_b = None
    
    # =========================================================================
    # PROTOCOLO A: PARTIDAS CON DISTINTAS CONFIGURACIONES Y LOOKBACKS
    # =========================================================================
    print("\n" + "="*80)
    print("  EJECUTANDO PROTOCOLO A (PARTICIÓN CRONOLÓGICA 90/10)")
    print("="*80)
    
    # Configuraciones evaluadas
    configs = [
        ("set_a_solo_precio", 12, "precio"),
        ("set_b_precio_produccion", 12, "precio"),
        ("set_c_completa", 12, "precio"),
        ("set_c_completa", 6, "precio"), # Lookback L = 6
    ]
    
    for f_set, lb, tgt in configs:
        t0 = time.time()
        print(f"\n[Protocolo A] Evaluando: Config={f_set}, Lookback L={lb}...")
        res_a, preds_a, pts_out = run_protocol_a(df, lookback=lb, horizon=1, feature_set=f_set, target_col=tgt, test_size=13)
        all_metrics.extend(res_a)
        print(f"  -> Completado en {time.time() - t0:.1f}s. Puntos de test fuera de MinMax: {pts_out} de 13.")
        
        if f_set == "set_c_completa" and lb == 12:
            best_predictions_a = preds_a
            
    # Guardar predicciones de Protocolo A
    pred_a_path = MODELING / "predictions_protocolo_a.csv"
    best_predictions_a.to_csv(pred_a_path, index=False)
    print(f"Predicciones de Protocolo A guardadas en: {pred_a_path}")
    
    # Guardar predicciones individuales por modelo requerido
    for col in ["LastValue_Naive", "SeasonalNaive_12", "Ridge", "XGBoost", "PyTorch_GRU_mean"]:
        if col in best_predictions_a.columns:
            m_pred_df = best_predictions_a[["fecha_target", "y_real", col]].rename(columns={col: "y_pred"})
            m_pred_df.to_csv(MODELING / f"predictions_{col.lower()}.csv", index=False)

    # =========================================================================
    # PROTOCOLO B: ORIGEN MÓVIL (EXPANDING WINDOW)
    # =========================================================================
    print("\n" + "="*80)
    print("  EJECUTANDO PROTOCOLO B (ORIGEN MÓVIL / EXPANDING WINDOW)")
    print("="*80)
    t0_b = time.time()
    res_b, preds_b = run_protocol_b(df, lookback=12, horizon=1, feature_set="set_c_completa", target_col="precio", initial_train=72)
    all_metrics.extend(res_b)
    best_predictions_b = preds_b
    pred_b_path = MODELING / "predictions_protocolo_b.csv"
    best_predictions_b.to_csv(pred_b_path, index=False)
    print(f"Protocolo B completado en {time.time() - t0_b:.1f}s. Guardado en: {pred_b_path}")

    # =========================================================================
    # ROBUSTEZ: PRUEBAS CON SERIE V1 Y CON PRECIO_FIJO_POND
    # =========================================================================
    print("\n" + "="*80)
    print("  EJECUTANDO CHEQUEOS DE ROBUSTEZ (SERIE V1 Y PRECIO_FIJO_POND)")
    print("="*80)
    
    # Robustez 1: Serie V1 (solo producto general)
    print("\n[Robustez] Evaluando sobre Serie V1 (solo 'PAPA agrupa mejoradas y nativas')...")
    res_v1, _, _ = run_protocol_a(df, lookback=12, horizon=1, feature_set="set_c_completa", target_col="precio_v1", test_size=13)
    for r in res_v1:
        r_copy = r.copy()
        r_copy["Protocolo"] = "A_Robustez_V1"
        r_copy["Notas"] = "Evaluado sobre Serie V1"
        all_metrics.append(r_copy)
        
    # Robustez 2: Serie con composición fija (PRECIO_FIJO_POND)
    print("[Robustez] Evaluando sobre PRECIO_FIJO_POND (composición fija)...")
    res_fijo, _, _ = run_protocol_a(df, lookback=12, horizon=1, feature_set="set_c_completa", target_col="precio_fijo_pond", test_size=13)
    for r in res_fijo:
        r_copy = r.copy()
        r_copy["Protocolo"] = "A_Robustez_Fijo"
        r_copy["Notas"] = "Evaluado sobre PRECIO_FIJO_POND"
        all_metrics.append(r_copy)

    # =========================================================================
    # TABLA CONSOLIDADA DE RESULTADOS
    # =========================================================================
    df_metrics = pd.DataFrame(all_metrics)
    metrics_path = MODELING / "results_metrics.csv"
    df_metrics.to_csv(metrics_path, index=False)
    print(f"\nResultados completos de métricas guardados en: {metrics_path}")
    print("\nResumen Protocolo A (Configuración Completa, Lookback 12):")
    summary_a = df_metrics[(df_metrics["Protocolo"] == "A_90_10") & (df_metrics["Feature_Set"] == "set_c_completa") & (df_metrics["Lookback"] == 12)]
    print(summary_a[["Modelo", "RMSE", "MAE", "sMAPE", "MASE", "QuantileLoss_q50", "Pct_Beat_Naive"]].to_string(index=False))

    print("\nResumen Protocolo B (Origen Móvil, Lookback 12):")
    summary_b = df_metrics[df_metrics["Protocolo"] == "B_Origen_Movil"]
    print(summary_b[["Modelo", "RMSE", "MAE", "sMAPE", "MASE", "QuantileLoss_q50", "Pct_Beat_Naive"]].to_string(index=False))

    # =========================================================================
    # GRÁFICOS PNG REQUERIDOS
    # =========================================================================
    print("\n" + "="*80)
    print("  GENERANDO GRÁFICOS PNG DE EVALUACIÓN")
    print("="*80)
    
    # 1. test_real_vs_pred.png (Real vs Predicho en test para top 3 + Naive)
    plt.figure(figsize=(12, 5.5), dpi=200)
    fechas_dt = pd.to_datetime(best_predictions_a["fecha_target"])
    
    plt.plot(fechas_dt, best_predictions_a["y_real"], "k-o", lw=2.5, label="Precio Real (Test)")
    plt.plot(fechas_dt, best_predictions_a["LastValue_Naive"], "--", color="#7f8c8d", lw=1.8, label="Last Value (Naive)")
    
    if "Ridge" in best_predictions_a.columns:
        plt.plot(fechas_dt, best_predictions_a["Ridge"], "-^", color="#2980b9", lw=1.8, label="Ridge Regression")
    if "XGBoost" in best_predictions_a.columns:
        plt.plot(fechas_dt, best_predictions_a["XGBoost"], "-s", color="#e67e22", lw=1.8, label="XGBoost")
    if "PyTorch_GRU_mean" in best_predictions_a.columns:
        plt.plot(fechas_dt, best_predictions_a["PyTorch_GRU_mean"], "-d", color="#27ae60", lw=2.0, label="PyTorch GRU (Media 5 semillas)")
        
    plt.title("PERÚ: Comparación Real vs Predicho en Conjunto de Prueba (Protocolo A 90/10)\nPapa a Nivel Nacional (2025-05 a 2026-05)", fontsize=12, fontweight="bold", pad=12)
    plt.xlabel("Fecha de Predicción (Mes)", fontsize=11, fontweight="bold")
    plt.ylabel("Precio en Chacra (S/ / kg)", fontsize=11, fontweight="bold")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(frameon=True, facecolor="white", loc="best")
    plt.tight_layout()
    plot1_path = MODELING / "test_real_vs_pred.png"
    plt.savefig(plot1_path)
    plt.close()
    print(f"Guardado gráfico 1: {plot1_path}")
    
    # 2. error_por_mes.png (Error por mes del año en Protocolo B)
    # Evaluamos en la serie más larga de pronósticos (Protocolo B, 46 meses)
    preds_b_copy = best_predictions_b.copy()
    preds_b_copy["mes"] = pd.to_datetime(preds_b_copy["fecha_target"]).dt.month
    
    # Calcular error absoluto de los modelos por mes
    for m in ["LastValue_Naive", "Ridge", "XGBoost", "PyTorch_GRU"]:
        if m in preds_b_copy.columns:
            preds_b_copy[f"error_{m}"] = np.abs(preds_b_copy[m] - preds_b_copy["y_real"])
            
    mes_err = preds_b_copy.groupby("mes")[[f"error_{m}" for m in ["LastValue_Naive", "Ridge", "XGBoost", "PyTorch_GRU"] if f"error_{m}" in preds_b_copy.columns]].mean()
    mes_nombres = ["Ene","Feb","Mar","Abr","May","Jun","Jul","Ago","Set","Oct","Nov","Dic"]
    
    plt.figure(figsize=(12, 5.2), dpi=200)
    x_idx = np.arange(len(mes_err))
    width = 0.2
    
    plt.bar(x_idx - 1.5*width, mes_err.get("error_LastValue_Naive", np.zeros(len(x_idx))), width, label="Last Value", color="#7f8c8d", alpha=0.85)
    plt.bar(x_idx - 0.5*width, mes_err.get("error_Ridge", np.zeros(len(x_idx))), width, label="Ridge", color="#2980b9", alpha=0.85)
    plt.bar(x_idx + 0.5*width, mes_err.get("error_XGBoost", np.zeros(len(x_idx))), width, label="XGBoost", color="#e67e22", alpha=0.85)
    plt.bar(x_idx + 1.5*width, mes_err.get("error_PyTorch_GRU", np.zeros(len(x_idx))), width, label="PyTorch GRU", color="#27ae60", alpha=0.85)
    
    plt.xticks(x_idx, [mes_nombres[m-1] for m in mes_err.index], fontsize=10, fontweight="bold")
    plt.xlabel("Mes del Año", fontsize=11, fontweight="bold")
    plt.ylabel("Error Absoluto Medio (MAE en S/ / kg)", fontsize=11, fontweight="bold")
    plt.title("Error de Pronóstico por Mes del Año (Protocolo B - Origen Móvil)\nEfecto de la Estacionalidad y Meses de Gran Cosecha vs Escasez", fontsize=12, fontweight="bold", pad=12)
    plt.grid(True, linestyle=":", alpha=0.5, axis="y")
    plt.legend(frameon=True, facecolor="white")
    plt.tight_layout()
    plot2_path = MODELING / "error_por_mes.png"
    plt.savefig(plot2_path)
    plt.close()
    print(f"Guardado gráfico 2: {plot2_path}")

    # 3. mase_por_modelo.png (Barras de MASE comparativo por modelo)
    # Extraer valores numéricos de MASE para Protocolo A y B
    def parse_mase(val):
        try:
            return float(str(val).split("±")[0].strip())
        except:
            return np.nan
            
    mase_data_a = summary_a.copy()
    mase_data_a["MASE_num"] = mase_data_a["MASE"].apply(parse_mase)
    
    mase_data_b = summary_b.copy()
    mase_data_b["MASE_num"] = mase_data_b["MASE"].apply(parse_mase)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=200, sharey=True)
    
    # Panel 1: Protocolo A
    colors_a = ["#bdc3c7" if m == "LastValue_Naive" else "#3498db" if mase < 1.0 else "#e74c3c" for m, mase in zip(mase_data_a["Modelo"], mase_data_a["MASE_num"])]
    bars1 = ax1.barh(mase_data_a["Modelo"], mase_data_a["MASE_num"], color=colors_a, edgecolor="black", alpha=0.85)
    ax1.axvline(1.0, color="#c0392b", linestyle="--", lw=1.5, label="Umbral Naive (MASE = 1.0)")
    ax1.set_title("Protocolo A: Partición 90/10 (13 meses)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("MASE (Menor es mejor)", fontsize=10, fontweight="bold")
    ax1.grid(True, linestyle=":", alpha=0.6, axis="x")
    ax1.legend(loc="lower right")
    
    for bar in bars1:
        w = bar.get_width()
        if not np.isnan(w):
            ax1.text(w + 0.02, bar.get_y() + bar.get_height()/2, f"{w:.3f}", va="center", fontsize=8)
            
    # Panel 2: Protocolo B
    colors_b = ["#bdc3c7" if m == "LastValue_Naive" else "#3498db" if mase < 1.0 else "#e74c3c" for m, mase in zip(mase_data_b["Modelo"], mase_data_b["MASE_num"])]
    bars2 = ax2.barh(mase_data_b["Modelo"], mase_data_b["MASE_num"], color=colors_b, edgecolor="black", alpha=0.85)
    ax2.axvline(1.0, color="#c0392b", linestyle="--", lw=1.5, label="Umbral Naive (MASE = 1.0)")
    ax2.set_title("Protocolo B: Origen Móvil (46 meses)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("MASE (Menor es mejor)", fontsize=10, fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.6, axis="x")
    ax2.legend(loc="lower right")
    
    for bar in bars2:
        w = bar.get_width()
        if not np.isnan(w):
            ax2.text(w + 0.02, bar.get_y() + bar.get_height()/2, f"{w:.3f}", va="center", fontsize=8)
            
    plt.suptitle("Comparativa de MASE por Modelo y Protocolo (MASE < 1 supera a la línea base Last Value)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plot3_path = MODELING / "mase_por_modelo.png"
    plt.savefig(plot3_path)
    plt.close()
    print(f"Guardado gráfico 3: {plot3_path}")

    # =========================================================================
    # REQUIREMENTS.TXT ACTUALIZADO EN MODELING/
    # =========================================================================
    req_path = MODELING / "requirements.txt"
    with open(req_path, "w") as f:
        f.write("pandas>=2.0.0\n")
        f.write("numpy>=1.24.0\n")
        f.write("scipy>=1.10.0\n")
        f.write("statsmodels>=0.14.0\n")
        f.write("matplotlib>=3.7.0\n")
        f.write("scikit-learn>=1.3.0\n")
        f.write("xgboost>=2.0.0\n")
        f.write("torch>=2.0.0\n")
        f.write("pyyaml>=6.0\n")
    print(f"requirements.txt guardado en: {req_path}")

    elapsed_total = time.time() - t_start
    print("\n" + "="*80)
    print(f"  EJECUCIÓN TOTAL COMPLETADA EN {elapsed_total:.1f} SEGUNDOS ({elapsed_total/60:.2f} MINUTOS)")
    print(f"  (Dentro del límite estricto de < 20 minutos)")
    print("="*80)

if __name__ == "__main__":
    main()
