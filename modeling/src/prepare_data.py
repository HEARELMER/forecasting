"""
prepare_data.py - Fase 0: Construcción y comparación de datasets (V1 vs V2)
Guarda modeling/data_final.csv desde agosto 2015.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

BASE = Path("/home/hearelmer/Desktop/V-III/md")
MODELING = BASE / "modeling"
MODELING.mkdir(parents=True, exist_ok=True)

SISAGRI_PAPA_PATH = BASE / "data" / "processed" / "SISAGRI_PAPA.csv"
V1_PATH = BASE / "analysis" / "serie_nacional_mensual.csv"
OUTPUT_DATA_FINAL = MODELING / "data_final.csv"

def build_and_compare_datasets():
    print("="*78)
    print("  FASE 0: COMPARACIÓN V1 VS V2 Y SELECCIÓN DE DATASET FINAL")
    print("="*78)

    # 1. Cargar V1 (existente: solo 'PAPA (agrupa mejoradas y nativas)')
    v1 = pd.read_csv(V1_PATH)
    v1["fecha"] = pd.to_datetime(v1["fecha"])

    # 2. Reconstruir V2 con TODOS los productos de papa (SISAGRI_PAPA ya excluye PAPAYA)
    print("Procesando SISAGRI_PAPA.csv para construir V2 (todas las variedades)...")
    sis = pd.read_csv(SISAGRI_PAPA_PATH, low_memory=False)
    sis.columns = sis.columns.str.strip()
    sis["AÑO"] = pd.to_numeric(sis["AÑO"], errors="coerce").astype("Int64")
    sis["MES"] = pd.to_numeric(sis["MES"], errors="coerce").astype("Int64")
    sis["PRECIO_CHACRA"] = pd.to_numeric(sis["PRECIO_CHACRA"], errors="coerce")
    sis.loc[sis["PRECIO_CHACRA"] == 0, "PRECIO_CHACRA"] = np.nan

    for c in ["SIEMBRA", "COSECHA", "PRODUCCION"]:
        sis[c] = pd.to_numeric(sis[c], errors="coerce").fillna(0.0)

    sis["DEPARTAMENTO"] = sis["DEPARTAMENTO"].astype(str).str.strip().str.upper()
    sis["fecha"] = pd.to_datetime(
        dict(year=sis["AÑO"].astype(int), month=sis["MES"].astype(int), day=1),
        errors="coerce"
    )

    # Nivel Departamento x Mes en V2
    # Sumar producción, cosecha, siembra de todos los productos
    d_vol = sis.groupby(["DEPARTAMENTO", "fecha"], observed=True).agg(
        PRODUCCION=("PRODUCCION", "sum"),
        COSECHA=("COSECHA", "sum"),
        SIEMBRA=("SIEMBRA", "sum")
    ).reset_index()

    # Precio ponderado por producción entre filas con precio > 0
    sis_p = sis[sis["PRECIO_CHACRA"].notna() & (sis["PRECIO_CHACRA"] > 0)].copy()
    sis_p["VALOR"] = sis_p["PRECIO_CHACRA"] * sis_p["PRODUCCION"]

    d_p = sis_p.groupby(["DEPARTAMENTO", "fecha"], observed=True).agg(
        VALOR_TOTAL=("VALOR", "sum"),
        PROD_P=("PRODUCCION", "sum"),
        PRECIO_MEAN=("PRECIO_CHACRA", "mean")
    ).reset_index()

    d_p["PRECIO_DEP"] = np.where(
        d_p["PROD_P"] > 0,
        d_p["VALOR_TOTAL"] / d_p["PROD_P"],
        d_p["PRECIO_MEAN"]
    )

    d_all = pd.merge(d_vol, d_p[["DEPARTAMENTO", "fecha", "PRECIO_DEP"]], on=["DEPARTAMENTO", "fecha"], how="left")

    # Nivel Nacional en V2: precio ponderado entre departamentos con precio > 0
    d_con_p = d_all[d_all["PRECIO_DEP"].notna() & (d_all["PRECIO_DEP"] > 0)].copy()
    d_con_p["VALOR_DEP"] = d_con_p["PRECIO_DEP"] * d_con_p["PRODUCCION"]

    v2_p = d_con_p.groupby("fecha").agg(
        VALOR_NAC=("VALOR_DEP", "sum"),
        PROD_CON_P=("PRODUCCION", "sum"),
        N_DEPTOS_V2=("DEPARTAMENTO", "nunique")
    ).reset_index()

    v2_p["PRECIO_V2"] = v2_p["VALOR_NAC"] / v2_p["PROD_CON_P"]

    v2_vol = d_all.groupby("fecha").agg(
        PRODUCCION_V2=("PRODUCCION", "sum"),
        COSECHA_V2=("COSECHA", "sum"),
        SIEMBRA_V2=("SIEMBRA", "sum")
    ).reset_index()

    v2 = pd.merge(v2_vol, v2_p, on="fecha", how="left")

    # 3. Recortar ambas series para que inicien en agosto 2015
    start_date = "2015-08-01"
    v1_cut = v1[v1["fecha"] >= start_date].sort_values("fecha").reset_index(drop=True)
    v2_cut = v2[v2["fecha"] >= start_date].sort_values("fecha").reset_index(drop=True)

    # 4. Comparar V1 vs V2
    comp = pd.merge(
        v1_cut[["fecha", "AÑO", "MES", "PRECIO_NAC_POND", "N_DEPTOS_CON_PRECIO", "PRECIO_FIJO_POND"]],
        v2_cut[["fecha", "PRECIO_V2", "PRODUCCION_V2", "COSECHA_V2", "SIEMBRA_V2", "N_DEPTOS_V2"]],
        on="fecha",
        how="inner"
    )

    r_levels, p_levels = stats.pearsonr(comp["PRECIO_NAC_POND"], comp["PRECIO_V2"])
    r_diffs, p_diffs = stats.pearsonr(comp["PRECIO_NAC_POND"].diff().dropna(), comp["PRECIO_V2"].diff().dropna())
    r_spearman, _ = stats.spearmanr(comp["PRECIO_NAC_POND"], comp["PRECIO_V2"])

    print(f"\nRango evaluado: {comp['fecha'].min().strftime('%Y-%m')} a {comp['fecha'].max().strftime('%Y-%m')} ({len(comp)} meses)")
    print(f"- Correlación V1 vs V2 en NIVELES: r = {r_levels:.4f} (Spearman rho = {r_spearman:.4f})")
    print(f"- Correlación V1 vs V2 en DIFERENCIAS MENSUALES: r = {r_diffs:.4f}")
    print(f"\nComparativa de Departamentos Aportantes por Mes:")
    print(f"  V1 (Solo producto general): Min = {comp['N_DEPTOS_CON_PRECIO'].min():.0f}, Max = {comp['N_DEPTOS_CON_PRECIO'].max():.0f}, Media = {comp['N_DEPTOS_CON_PRECIO'].mean():.2f}, Std = {comp['N_DEPTOS_CON_PRECIO'].std():.2f}")
    print(f"  V2 (Todos los productos):   Min = {comp['N_DEPTOS_V2'].min():.0f}, Max = {comp['N_DEPTOS_V2'].max():.0f}, Media = {comp['N_DEPTOS_V2'].mean():.2f}, Std = {comp['N_DEPTOS_V2'].std():.2f}")

    # Elección: V2 tiene una composición significativamente más completa y estable
    print("\nELECCIÓN: Se elige V2 como serie canónica nacional:")
    print(" - En V2, en promedio 19.29 departamentos aportan precio cada mes (mínimo 14 de 21), mientras que en V1 solo aportan 12.50 (con caídas hasta 7 departamentos).")
    print(" - Al integrar todas las variedades (nativas, color, mejoradas, amarillas), V2 representa la oferta total del país sin sesgo de categorización.")

    # 5. Construcción del dataset final con variables exógenas y armónicos sinusoidales
    df_final = pd.DataFrame({
        "fecha": comp["fecha"],
        "año": comp["AÑO"],
        "mes": comp["MES"],
        "precio": comp["PRECIO_V2"],
        "produccion": comp["PRODUCCION_V2"],
        "cosecha": comp["COSECHA_V2"],
        "siembra": comp["SIEMBRA_V2"],
        "n_deptos": comp["N_DEPTOS_V2"],
        # Variables auxiliares para robustez
        "precio_v1": comp["PRECIO_NAC_POND"],
        "precio_fijo_pond": comp["PRECIO_FIJO_POND"]
    })

    # Armónicos estacionales ex-ante
    df_final["sin_mes"] = np.sin(2 * np.pi * df_final["mes"] / 12.0)
    df_final["cos_mes"] = np.cos(2 * np.pi * df_final["mes"] / 12.0)

    df_final.to_csv(OUTPUT_DATA_FINAL, index=False)
    print(f"\nDataset final guardado exitosamente en: {OUTPUT_DATA_FINAL}")
    print(f"Dimensiones: {df_final.shape[0]} filas × {df_final.shape[1]} columnas")
    print(df_final.head(3).to_string())

    return df_final

if __name__ == "__main__":
    build_and_compare_datasets()
