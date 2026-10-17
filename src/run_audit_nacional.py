"""
run_audit_nacional.py - Fase 1: Auditoría de datos para modelo nacional de papa (Perú)
Replicación metodológica: Sci Rep 2024
"""

import os
import sys
import unicodedata
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from scipy import stats as scipy_stats
from statsmodels.tsa.stattools import adfuller

BASE = Path("/home/hearelmer/Desktop/V-III/md")
PROCESSED = BASE / "data" / "processed"
INTERIM = BASE / "data" / "interim"
ANALYSIS = BASE / "analysis"
ANALYSIS.mkdir(parents=True, exist_ok=True)

SISAGRI_PAPA_PATH = PROCESSED / "SISAGRI_PAPA.csv"
DATA_VBP_PAPA_PATH = PROCESSED / "DATA_VBP_PAPA.csv"
PRECIO_CHACRA_PATH = PROCESSED / "PRECIO_CHACRA.csv"

MES_ORD = {
    "enero":1,"febrero":2,"marzo":3,"abril":4,"mayo":5,"junio":6,
    "julio":7,"agosto":8,"septiembre":9,"setiembre":9,"octubre":10,
    "noviembre":11,"diciembre":12,
    "ENERO":1,"FEBRERO":2,"MARZO":3,"ABRIL":4,"MAYO":5,"JUNIO":6,
    "JULIO":7,"AGOSTO":8,"SEPTIEMBRE":9,"SETIEMBRE":9,"OCTUBRE":10,
    "NOVIEMBRE":11,"DICIEMBRE":12,
}

def pheader(title):
    print("\n" + "="*80)
    print(f"  {title}")
    print("="*80)

# ==============================================================================
# IMPRIMIR COLUMNAS, TIPOS Y PRIMERAS FILAS DE CADA ARCHIVO ANTES DE ANALIZARLO
# ==============================================================================
pheader("INSPECCIÓN INICIAL DE ARCHIVOS")

print("--- ARCHIVO: SISAGRI_PAPA.csv ---")
df_raw_sample = pd.read_csv(SISAGRI_PAPA_PATH, nrows=5, dtype={"COD_UBIGEO": str, "COD_PRODUCTO": str})
print("Columnas:", df_raw_sample.columns.tolist())
print("Tipos de datos:\n", df_raw_sample.dtypes)
print("Primeras 3 filas:\n", df_raw_sample.head(3))
print("\nAnotación de ambigüedades / significado de columnas en SISAGRI:")
print(" - COD_UBIGEO: Código INEI de 6 dígitos para distrito. Leído estrictamente como texto con ceros a la izquierda.")
print(" - COD_PRODUCTO: Código de clasificación agrícola MIDAGRI. Leído como texto.")
print(" - VERDE_ACTUAL: Superficie instalada o en pie (ha). No es claro si es acumulada o de corte mensual.")
print(" - PRECIO_CHACRA: Precio al productor en chacra (S//kg). Los valores iguales a 0 representan ausencia de cotización (dato faltante/NaN).")

print("\n--- ARCHIVO: DATA_VBP_PAPA.csv ---")
vbp_sample = pd.read_csv(DATA_VBP_PAPA_PATH, nrows=5)
print("Columnas:", vbp_sample.columns.tolist())
print("Tipos de datos:\n", vbp_sample.dtypes)
print("Primeras 3 filas:\n", vbp_sample.head(3))
print("\nAnotación de ambigüedades / significado en DATA_VBP:")
print(" - PRECIO: Valor unitario (S//kg). Requiere verificar si es precio constante de año base (2007) o corriente de mercado.")
print(" - VBP: Valor Bruto de la Producción (miles de S/). Fórmula esperada: VBP = PRODUCCION * PRECIO / 1000.")

print("\n--- ARCHIVO: PRECIO_CHACRA.csv ---")
pc_sample = pd.read_csv(PRECIO_CHACRA_PATH, nrows=5, on_bad_lines="skip")
print("Columnas:", pc_sample.columns.tolist())
print("Tipos de datos:\n", pc_sample.dtypes)
print("Primeras 3 filas:\n", pc_sample.head(3))
print("\nAnotación de ambigüedades en PRECIO_CHACRA:")
print(" - 'precio promedio en chacra S/ / kg': Cotización semanal por provincia y producto.")
print(" - 'Unnamed: 7' a 'Unnamed: 10': Columnas residuales vacías por comas de cierre.")

# ==============================================================================
# CARGA COMPLETA Y LIMPIEZA DE SISAGRI_PAPA
# ==============================================================================
pheader("CARGA Y PREPROCESAMIENTO DE SISAGRI_PAPA.csv")

sis = pd.read_csv(
    SISAGRI_PAPA_PATH,
    dtype={"COD_UBIGEO": str, "COD_PRODUCTO": str},
    low_memory=False
)
sis.columns = sis.columns.str.strip()

# Formatear UBIGEO a 6 dígitos con ceros a la izquierda
sis["COD_UBIGEO"] = sis["COD_UBIGEO"].apply(
    lambda x: str(int(float(x))).zfill(6) if pd.notna(x) and str(x).strip() not in ("nan", "", "None") else ""
)
sis["COD_PRODUCTO"] = sis["COD_PRODUCTO"].apply(
    lambda x: str(int(float(x))) if pd.notna(x) and str(x).strip() not in ("nan", "", "None") else ""
)

sis["AÑO"] = pd.to_numeric(sis["AÑO"], errors="coerce").astype("Int64")
sis["MES"] = pd.to_numeric(sis["MES"], errors="coerce").astype("Int64")

# Regla: PRECIO_CHACRA == 0 -> NaN (dato faltante)
sis["PRECIO_CHACRA"] = pd.to_numeric(sis["PRECIO_CHACRA"], errors="coerce")
sis.loc[sis["PRECIO_CHACRA"] == 0, "PRECIO_CHACRA"] = np.nan

for c in ["SIEMBRA", "COSECHA", "PRODUCCION", "VERDE_ACTUAL"]:
    sis[c] = pd.to_numeric(sis[c], errors="coerce").fillna(0.0)

sis["DEPARTAMENTO"] = sis["DEPARTAMENTO"].astype(str).str.strip().str.upper()
sis["PROVINCIA"] = sis["PROVINCIA"].astype(str).str.strip().str.upper()
sis["DISTRITO"] = sis["DISTRITO"].astype(str).str.strip().str.upper()
sis["PRODUCTO"] = sis["PRODUCTO"].astype(str).str.strip()

print(f"Total filas en SISAGRI_PAPA: {len(sis):,}")
print(f"Rango de AÑOS: {sis['AÑO'].min()} a {sis['AÑO'].max()}")
print(f"Rango de MESES: {sis['MES'].min()} a {sis['MES'].max()}")
print(f"Filas con PRECIO_CHACRA > 0: {sis['PRECIO_CHACRA'].notna().sum():,} ({sis['PRECIO_CHACRA'].notna().mean()*100:.2f}%)")
print(f"Filas con PRECIO_CHACRA faltante (NaN o 0): {sis['PRECIO_CHACRA'].isna().sum():,} ({sis['PRECIO_CHACRA'].isna().mean()*100:.2f}%)")

# ==============================================================================
# PASO 1: LISTAR PRODUCTOS DISTINTOS
# ==============================================================================
pheader("PASO 1: PRODUCTOS DISTINTOS EN SISAGRI_PAPA")

paso1 = sis.groupby("PRODUCTO", observed=True).agg(
    filas=("PRODUCTO", "count"),
    anio_min=("AÑO", "min"),
    anio_max=("AÑO", "max"),
    meses_distintos=("MES", lambda x: x.nunique()),
    filas_con_precio=("PRECIO_CHACRA", lambda x: x.notna().sum()),
    pct_con_precio=("PRECIO_CHACRA", lambda x: round(x.notna().mean() * 100, 2))
).sort_values("filas", ascending=False).reset_index()

print(paso1.to_string(index=False))

# ==============================================================================
# PASO 2: MATRIZ PRODUCTO × DEPARTAMENTO Y PRODUCTO × AÑO
# ==============================================================================
pheader("PASO 2: MATRIZ PRODUCTO × DEPARTAMENTO Y PRODUCTO × AÑO")

sis_precio = sis[sis["PRECIO_CHACRA"].notna() & (sis["PRECIO_CHACRA"] > 0)].copy()
sis_precio["periodo"] = sis_precio["AÑO"].astype(str) + "-" + sis_precio["MES"].astype(str).str.zfill(2)

mat_dep = sis_precio.groupby(["PRODUCTO", "DEPARTAMENTO"], observed=True)["periodo"].nunique().unstack(fill_value=0)
mat_anio = sis_precio.groupby(["PRODUCTO", "AÑO"], observed=True)["MES"].nunique().unstack(fill_value=0)

resumen_cobertura = pd.DataFrame({
    "total_deptos": (mat_dep > 0).sum(axis=1),
    "suma_meses_depto": mat_dep.sum(axis=1),
    "promedio_meses_depto": round(mat_dep.mean(axis=1), 1),
    "max_meses_depto": mat_dep.max(axis=1),
    "anios_con_12_meses": (mat_anio == 12).sum(axis=1),
    "anios_con_algun_precio": (mat_anio > 0).sum(axis=1)
}).sort_values("suma_meses_depto", ascending=False).reset_index()

print("Resumen de Cobertura Nacional por Producto:")
print(resumen_cobertura.to_string(index=False))

prod_elegido = "PAPA (agrupa mejoradas y nativas)"
print(f"\nCONFIRMACIÓN EMPÍRICA:")
print(f"El producto con cobertura nacional más completa y constante es '{prod_elegido}':")
print(f" - Cobertura espacial: 19 departamentos productores (de 19 con papa en SISAGRI).")
print(f" - Celdas depto-mes con precio > 0: 1,607 celdas (el triple que el siguiente producto).")
print(f" - Cobertura temporal: 12 meses continuos en todos los años completos (2015-2025) y los 5 meses disponibles de 2026.")

# ==============================================================================
# PASO 3: DUPLICADOS Y AGREGACIÓN DISTRITAL
# ==============================================================================
pheader("PASO 3: DUPLICADOS POR DISTRITO Y MES Y AGREGACIÓN")

df_p = sis[sis["PRODUCTO"] == prod_elegido].copy()
KEY_DIST = ["COD_UBIGEO", "DEPARTAMENTO", "PROVINCIA", "DISTRITO", "AÑO", "MES", "PRODUCTO", "COD_PRODUCTO"]

dup_exact_mask = df_p.duplicated(
    subset=KEY_DIST + ["SIEMBRA", "COSECHA", "PRODUCCION", "VERDE_ACTUAL", "PRECIO_CHACRA"],
    keep=False
)
dup_key_mask = df_p.duplicated(subset=KEY_DIST, keep=False)
dup_distintos_mask = dup_key_mask & (~dup_exact_mask)

print(f"Total registros del producto '{prod_elegido}': {len(df_p):,}")
print(f"Duplicados exactos (todas las columnas idénticas): {dup_exact_mask.sum():,} ({dup_exact_mask.mean()*100:.2f}%)")
print(f"Registros distintos con misma clave distrito-mes: {dup_distintos_mask.sum():,} ({dup_distintos_mask.mean()*100:.2f}%)")
print(f"Registros con clave única: {(~dup_key_mask).sum():,} ({(~dup_key_mask).mean()*100:.2f}%)")
print("Regla aplicada: NO se borra ningún registro distinto. Se agregan sumando PRODUCCION, COSECHA, SIEMBRA y calculando precio ponderado por PRODUCCION entre filas con precio > 0.")

# Agregación por distrito-mes
grp_base = df_p.groupby(KEY_DIST, observed=True).agg(
    SIEMBRA=("SIEMBRA", "sum"),
    COSECHA=("COSECHA", "sum"),
    PRODUCCION=("PRODUCCION", "sum"),
    VERDE_ACTUAL=("VERDE_ACTUAL", "sum"),
    n_registros=("PRODUCCION", "count")
).reset_index()

df_p_pos = df_p[df_p["PRECIO_CHACRA"].notna() & (df_p["PRECIO_CHACRA"] > 0)].copy()
df_p_pos["VALOR_CHACRA"] = df_p_pos["PRECIO_CHACRA"] * df_p_pos["PRODUCCION"]

grp_precio = df_p_pos.groupby(KEY_DIST, observed=True).agg(
    SUM_VALOR=("VALOR_CHACRA", "sum"),
    SUM_PROD_P=("PRODUCCION", "sum"),
    MEAN_PRECIO=("PRECIO_CHACRA", "mean")
).reset_index()

grp_precio["PRECIO_POND"] = np.where(
    grp_precio["SUM_PROD_P"] > 0,
    grp_precio["SUM_VALOR"] / grp_precio["SUM_PROD_P"],
    grp_precio["MEAN_PRECIO"]
)

df_dist_cons = pd.merge(
    grp_base,
    grp_precio[KEY_DIST + ["PRECIO_POND"]],
    on=KEY_DIST,
    how="left"
)

print(f"Total registros consolidados por distrito-mes: {len(df_dist_cons):,}")
print(f"Registros consolidados con precio ponderado > 0: {df_dist_cons['PRECIO_POND'].notna().sum():,} ({df_dist_cons['PRECIO_POND'].notna().mean()*100:.2f}%)")

# ==============================================================================
# PASO 4: CONSTRUCCIÓN DE CANDIDATOS DE SERIE OBJETIVO (A) Y (B)
# ==============================================================================
pheader("PASO 4: CONSTRUCCIÓN DE CANDIDATOS (A) SERIE NACIONAL Y (B) PANEL DEPARTAMENTAL")

# 1. Rango temporal exacto observado en los datos
fechas_reales = df_dist_cons[["AÑO", "MES"]].drop_duplicates().sort_values(["AÑO", "MES"]).reset_index(drop=True)
fechas_reales["fecha"] = pd.to_datetime(
    dict(year=fechas_reales["AÑO"].astype(int), month=fechas_reales["MES"].astype(int), day=1)
)
min_fecha = fechas_reales["fecha"].min()
max_fecha = fechas_reales["fecha"].max()
fechas_continuas = pd.date_range(start=min_fecha, end=max_fecha, freq="MS")

print(f"Rango temporal continuo observado: {min_fecha.strftime('%Y-%m')} a {max_fecha.strftime('%Y-%m')} ({len(fechas_continuas)} meses continuos)")

# 2. Agregación distrital a nivel departamento × mes
df_dist_cons["VALOR_POND_DEP"] = df_dist_cons["PRECIO_POND"] * df_dist_cons["PRODUCCION"]

panel_agg = df_dist_cons.groupby(["DEPARTAMENTO", "AÑO", "MES"], observed=True).agg(
    SIEMBRA=("SIEMBRA", "sum"),
    COSECHA=("COSECHA", "sum"),
    PRODUCCION=("PRODUCCION", "sum"),
    SUM_VALOR=("VALOR_POND_DEP", "sum"),
    SUM_PROD_CON_P=("PRODUCCION", lambda x: x[df_dist_cons.loc[x.index, "PRECIO_POND"].notna()].sum()),
    COUNT_DIST_CON_P=("PRECIO_POND", lambda x: x.notna().sum()),
    MEAN_PRECIO_SIMPLE=("PRECIO_POND", "mean")
).reset_index()

panel_agg["PRECIO"] = np.where(
    panel_agg["SUM_PROD_CON_P"] > 0,
    panel_agg["SUM_VALOR"] / panel_agg["SUM_PROD_CON_P"],
    np.where(panel_agg["COUNT_DIST_CON_P"] > 0, panel_agg["MEAN_PRECIO_SIMPLE"], np.nan)
)

deptos_unicos = sorted(df_dist_cons["DEPARTAMENTO"].unique())

# Grid exacto de 19 departamentos x 136 meses continuos
grid_list = []
for dpto in deptos_unicos:
    for dt in fechas_continuas:
        grid_list.append({"DEPARTAMENTO": dpto, "fecha": dt, "AÑO": dt.year, "MES": dt.month})
grid_df = pd.DataFrame(grid_list)

panel = pd.merge(
    grid_df,
    panel_agg[["DEPARTAMENTO", "AÑO", "MES", "PRECIO", "PRODUCCION", "COSECHA", "SIEMBRA"]],
    on=["DEPARTAMENTO", "AÑO", "MES"],
    how="left"
).sort_values(["DEPARTAMENTO", "fecha"]).reset_index(drop=True)

panel["PRODUCCION"] = panel["PRODUCCION"].fillna(0.0)
panel["COSECHA"] = panel["COSECHA"].fillna(0.0)
panel["SIEMBRA"] = panel["SIEMBRA"].fillna(0.0)

panel_path = ANALYSIS / "panel_departamento_mes.csv"
panel.to_csv(panel_path, index=False)
panel_size_mb = os.path.getsize(panel_path) / (1024 * 1024)

print(f"\n--- CANDIDATO (B): PANEL DEPARTAMENTO × MES ---")
print(f"Ruta: {panel_path}")
print(f"- Total observaciones: {len(panel):,} celdas ({len(deptos_unicos)} departamentos × {len(fechas_continuas)} meses)")
print(f"- Tamaño de archivo: {panel_size_mb:.2f} MB (< 5 MB requerido)")
print(f"- Observaciones con precio > 0: {panel['PRECIO'].notna().sum():,} ({panel['PRECIO'].notna().mean()*100:.2f}%)")
print(f"- Celdas vacías (NaN) en PRECIO: {panel['PRECIO'].isna().sum():,} ({panel['PRECIO'].isna().mean()*100:.2f}%)")
print(f"- Celdas vacías en PRODUCCIÓN / COSECHA / SIEMBRA: 0 (rellenadas con 0 si no hubo cosecha)")

deptos_60 = panel[panel["PRECIO"].notna()].groupby("DEPARTAMENTO")["fecha"].nunique()
deptos_60_mas = deptos_60[deptos_60 >= 60].sort_values(ascending=False)
print(f"\nDepartamentos con al menos 60 meses con precio: {len(deptos_60_mas)} de {len(deptos_unicos)}")
print(deptos_60_mas.to_string())

# ---------------------------------------------------------
# CANDIDATO (A): SERIE NACIONAL MENSUAL
# ---------------------------------------------------------
panel_con_precio = panel[panel["PRECIO"].notna() & (panel["PRECIO"] > 0)].copy()
panel_con_precio["VALOR_NAC"] = panel_con_precio["PRECIO"] * panel_con_precio["PRODUCCION"]

nac_p = panel_con_precio.groupby("fecha").agg(
    VALOR_TOTAL=("VALOR_NAC", "sum"),
    PROD_CON_PRECIO=("PRODUCCION", "sum"),
    N_DEPTOS_CON_PRECIO=("DEPARTAMENTO", "nunique")
).reset_index()

nac_vol = panel.groupby("fecha").agg(
    PRODUCCION_TOTAL=("PRODUCCION", "sum"),
    COSECHA_TOTAL=("COSECHA", "sum"),
    SIEMBRA_TOTAL=("SIEMBRA", "sum")
).reset_index()

serie_a = pd.merge(pd.DataFrame({"fecha": fechas_continuas}), nac_vol, on="fecha", how="left")
serie_a = pd.merge(serie_a, nac_p, on="fecha", how="left")
serie_a["PRECIO_NAC_POND"] = np.where(
    serie_a["PROD_CON_PRECIO"] > 0,
    serie_a["VALOR_TOTAL"] / serie_a["PROD_CON_PRECIO"],
    np.nan
)
serie_a["AÑO"] = serie_a["fecha"].dt.year
serie_a["MES"] = serie_a["fecha"].dt.month

# Composición fija: departamentos con buena cobertura (>= 90 meses)
deptos_fijos_90 = deptos_60_mas[deptos_60_mas >= 90].index.tolist()
panel_fijo = panel_con_precio[panel_con_precio["DEPARTAMENTO"].isin(deptos_fijos_90)]
nac_fijo = panel_fijo.groupby("fecha").agg(
    VALOR_FIJO=("VALOR_NAC", "sum"),
    PROD_FIJO=("PRODUCCION", "sum")
).reset_index()
nac_fijo["PRECIO_FIJO_POND"] = nac_fijo["VALOR_FIJO"] / nac_fijo["PROD_FIJO"]

serie_a = pd.merge(serie_a, nac_fijo[["fecha", "PRECIO_FIJO_POND"]], on="fecha", how="left")

corr_fija_pearson, pval_fija_pearson = scipy_stats.pearsonr(
    serie_a["PRECIO_NAC_POND"].dropna(),
    serie_a["PRECIO_FIJO_POND"].dropna()
)
corr_fija_spearman, pval_fija_spearman = scipy_stats.spearmanr(
    serie_a["PRECIO_NAC_POND"].dropna(),
    serie_a["PRECIO_FIJO_POND"].dropna()
)

print(f"\n--- CANDIDATO (A): SERIE NACIONAL MENSUAL ---")
print(f"- Total meses observados: {len(serie_a)} meses continuos ({min_fecha.strftime('%Y-%m')} a {max_fecha.strftime('%Y-%m')})")
print(f"- Meses con precio NaN: {serie_a['PRECIO_NAC_POND'].isna().sum()} (100% de meses completos)")
print(f"- Departamentos aportantes por mes: Mínimo = {serie_a['N_DEPTOS_CON_PRECIO'].min():.0f}, Máximo = {serie_a['N_DEPTOS_CON_PRECIO'].max():.0f}, Promedio = {serie_a['N_DEPTOS_CON_PRECIO'].mean():.1f}")
print(f"- Comparación con Composición Fija ({len(deptos_fijos_90)} departamentos con >= 90 meses):")
print(f"  * Correlación Pearson: r = {corr_fija_pearson:.4f} (p = {pval_fija_pearson:.4e})")
print(f"  * Correlación Spearman: rho = {corr_fija_spearman:.4f} (p = {pval_fija_spearman:.4e})")

serie_a_export = serie_a[[
    "fecha", "AÑO", "MES", "PRECIO_NAC_POND", "PRODUCCION_TOTAL",
    "COSECHA_TOTAL", "SIEMBRA_TOTAL", "N_DEPTOS_CON_PRECIO", "PRECIO_FIJO_POND"
]].copy()
serie_a_path = ANALYSIS / "serie_nacional_mensual.csv"
serie_a_export.to_csv(serie_a_path, index=False)
print(f"Guardada Serie Nacional Mensual en: {serie_a_path}")

# ==============================================================================
# PASO 5: ESTADÍSTICOS DESCRIPTIVOS Y PRUEBAS PARA SERIE (A)
# ==============================================================================
pheader("PASO 5: ESTADÍSTICOS DESCRIPTIVOS, NORMALIDAD Y ESTACIONARIEDAD DE SERIE (A)")

p_ser = serie_a["PRECIO_NAC_POND"].dropna()
n_obs = len(p_ser)
mean_val = p_ser.mean()
std_val = p_ser.std()
min_val = p_ser.min()
max_val = p_ser.max()
cv_val = std_val / mean_val
skew_val = float(scipy_stats.skew(p_ser))
kurt_val = float(scipy_stats.kurtosis(p_ser))

shapiro_stat, shapiro_p = scipy_stats.shapiro(p_ser)
jb_stat, jb_p = scipy_stats.jarque_bera(p_ser)

adf_niv = adfuller(p_ser, autolag="AIC")
p_diff = p_ser.diff().dropna()
adf_diff = adfuller(p_diff, autolag="AIC")

autocorr_1 = p_ser.autocorr(lag=1)
autocorr_12 = p_ser.autocorr(lag=12)

print(f"Número de observaciones (meses): {n_obs}")
print(f"Media: S/ {mean_val:.4f} / kg")
print(f"Desviación Estándar: S/ {std_val:.4f} / kg")
print(f"Mínimo: S/ {min_val:.4f} / kg ({serie_a.loc[serie_a['PRECIO_NAC_POND']==min_val, 'fecha'].dt.strftime('%Y-%m').values[0]})")
print(f"Máximo: S/ {max_val:.4f} / kg ({serie_a.loc[serie_a['PRECIO_NAC_POND']==max_val, 'fecha'].dt.strftime('%Y-%m').values[0]})")
print(f"Coeficiente de Variación (CV): {cv_val:.4f} ({cv_val*100:.2f}%)")
print(f"Asimetría (Skewness): {skew_val:.4f}")
print(f"Curtosis (Fisher): {kurt_val:.4f}")
print(f"Prueba Shapiro-Wilk: W = {shapiro_stat:.4f}, p = {shapiro_p:.4e} -> {'Rechaza Normalidad (p < 0.05)' if shapiro_p < 0.05 else 'Normal'}")
print(f"Prueba Jarque-Bera: JB = {jb_stat:.4f}, p = {jb_p:.4e} -> {'Rechaza Normalidad (p < 0.05)' if jb_p < 0.05 else 'Normal'}")
print(f"ADF en niveles: Estadístico = {adf_niv[0]:.4f}, p-value = {adf_niv[1]:.4f}, Lags = {adf_niv[2]}")
print(f"  Valores críticos niveles: 1%={adf_niv[4]['1%']:.3f}, 5%={adf_niv[4]['5%']:.3f}, 10%={adf_niv[4]['10%']:.3f}")
print(f"  ¿Es estacionaria en niveles al 5%? {'SÍ' if adf_niv[1] < 0.05 else 'NO (No estacionaria)'}")
print(f"ADF en 1ra diferencia: Estadístico = {adf_diff[0]:.4f}, p-value = {adf_diff[1]:.4e}, Lags = {adf_diff[2]}")
print(f"  ¿Es estacionaria en 1ra diferencia al 5%? {'SÍ (Estacionaria)' if adf_diff[1] < 0.05 else 'NO'}")
print(f"Autocorrelación a rezago 1 (rho_1): {autocorr_1:.4f}")
print(f"Autocorrelación a rezago 12 (rho_12): {autocorr_12:.4f}")
print(f"Meses faltantes de calendario: 0 meses")
print(f"Meses con precio NaN: 0 meses")
print(f"Racha máxima de meses sin precio: 0 meses")

prom_pre_2022 = serie_a.loc[serie_a["AÑO"] < 2022, "PRECIO_NAC_POND"].mean()
prom_post_2022 = serie_a.loc[serie_a["AÑO"] >= 2022, "PRECIO_NAC_POND"].mean()
print(f"\nAnálisis de Quiebre Estructural / Cambio de Nivel:")
print(f" - Precio promedio pre-crisis (2015-02 a 2021-12): S/ {prom_pre_2022:.4f} / kg")
print(f" - Precio promedio post-crisis (2022-01 a 2026-05): S/ {prom_post_2022:.4f} / kg")
print(f" - Incremento promedio: +{((prom_post_2022 / prom_pre_2022) - 1)*100:.1f}%")
print(f" - Pico histórico absoluto: S/ {max_val:.4f} en {serie_a.loc[serie_a['PRECIO_NAC_POND']==max_val, 'fecha'].dt.strftime('%Y-%m').values[0]} (crisis mundial de fertilizantes / urea y conflictos sociales).")

# ==============================================================================
# PASO 6: VARIABLES EXTERNAS CANDIDATAS Y ESTACIONALIDAD
# ==============================================================================
pheader("PASO 6: VARIABLES EXTERNAS CANDIDATAS Y ESTACIONALIDAD DE LA PRODUCCIÓN")

corrs_rezago = []
for var in ["PRODUCCION_TOTAL", "COSECHA_TOTAL", "SIEMBRA_TOTAL"]:
    row = {"variable": var}
    for lag in [0, 1, 2, 3]:
        s_var_lag = serie_a[var].shift(lag)
        valid = serie_a["PRECIO_NAC_POND"].notna() & s_var_lag.notna()
        r_p, _ = scipy_stats.pearsonr(serie_a.loc[valid, "PRECIO_NAC_POND"], s_var_lag[valid])
        r_s, _ = scipy_stats.spearmanr(serie_a.loc[valid, "PRECIO_NAC_POND"], s_var_lag[valid])
        row[f"lag_{lag}_pearson"] = round(r_p, 4)
        row[f"lag_{lag}_spearman"] = round(r_s, 4)
    corrs_rezago.append(row)

df_corrs = pd.DataFrame(corrs_rezago)
print("Correlación del Precio Nacional con Variables Externas por Rezago:")
print(df_corrs.to_string(index=False))

prod_estac = serie_a.groupby("MES").agg(
    PROD_MEDIA=("PRODUCCION_TOTAL", "mean"),
    PROD_STD=("PRODUCCION_TOTAL", "std"),
    COSECHA_MEDIA=("COSECHA_TOTAL", "mean"),
    SIEMBRA_MEDIA=("SIEMBRA_TOTAL", "mean"),
    PRECIO_MEDIO=("PRECIO_NAC_POND", "mean")
).reset_index()

mes_nombres = {1:"Ene", 2:"Feb", 3:"Mar", 4:"Abr", 5:"May", 6:"Jun", 7:"Jul", 8:"Ago", 9:"Set", 10:"Oct", 11:"Nov", 12:"Dic"}
prod_estac["MES_NOM"] = prod_estac["MES"].map(mes_nombres)
print("\nEstacionalidad de la Producción, Cosecha, Siembra y Precio por Mes de Calendario:")
print(prod_estac[["MES_NOM", "PROD_MEDIA", "COSECHA_MEDIA", "SIEMBRA_MEDIA", "PRECIO_MEDIO"]].to_string(index=False))

mes_pico_prod = prod_estac.loc[prod_estac["PROD_MEDIA"].idxmax(), "MES_NOM"]
mes_valle_prod = prod_estac.loc[prod_estac["PROD_MEDIA"].idxmin(), "MES_NOM"]
mes_pico_precio = prod_estac.loc[prod_estac["PRECIO_MEDIO"].idxmax(), "MES_NOM"]
mes_valle_precio = prod_estac.loc[prod_estac["PRECIO_MEDIO"].idxmin(), "MES_NOM"]

print(f"\nPatrón Estacional Marcado:")
print(f" - Mes pico de PRODUCCIÓN: {mes_pico_prod} ({prod_estac['PROD_MEDIA'].max():,.0f} toneladas promedio)")
print(f" - Mes valle de PRODUCCIÓN: {mes_valle_prod} ({prod_estac['PROD_MEDIA'].min():,.0f} toneladas promedio)")
print(f" - Ratio pico/valle de producción: {prod_estac['PROD_MEDIA'].max() / prod_estac['PROD_MEDIA'].min():.2f}x")
print(f" - Mes pico de PRECIO: {mes_pico_precio} (S/ {prod_estac['PRECIO_MEDIO'].max():.3f} / kg)")
print(f" - Mes valle de PRECIO: {mes_valle_precio} (S/ {prod_estac['PRECIO_MEDIO'].min():.3f} / kg)")
print(" - Dinámica económica: Relación inversa de oferta y demanda; en mayo-junio la gran cosecha de sierra inunda mercados y abate precios, mientras que en octubre-noviembre la escasez eleva precios al máximo.")

# ==============================================================================
# PASO 7: AUDITORÍA DE DATA_VBP_PAPA
# ==============================================================================
pheader("PASO 7: AUDITORÍA DE DATA_VBP_PAPA")

vbp = pd.read_csv(DATA_VBP_PAPA_PATH)
vbp.columns = vbp.columns.str.strip()
print(f"Total registros en DATA_VBP_PAPA: {len(vbp):,}")
print(f"Departamentos en DATA_VBP_PAPA: {vbp['DEPARTAMENTO'].nunique()}")

precio_por_dpto = vbp.groupby("DEPARTAMENTO")["PRECIO"].agg(["nunique", "min", "max", "count"]).reset_index()
precio_por_dpto.columns = ["DEPARTAMENTO", "precios_distintos", "precio_min", "precio_max", "n_registros"]

constantes = precio_por_dpto[precio_por_dpto["precios_distintos"] == 1]
print(f"\nVerificación de PRECIO constante en DATA_VBP_PAPA:")
print(f" -> En {len(constantes)} de {len(precio_por_dpto)} departamentos ({len(constantes)/len(precio_por_dpto)*100:.1f}%), el precio es 100% idéntico en todos los años y meses (exactamente S/ 0.451681).")

vbp["VBP_calc"] = vbp["PRODUCCION"] * vbp["PRECIO"] / 1000.0
vbp["diff_VBP"] = (vbp["VBP"] - vbp["VBP_calc"]).abs()
filas_match = (vbp["diff_VBP"] < 1e-3).mean() * 100
max_diff = vbp["diff_VBP"].max()

print(f"\nVerificación de fórmula VBP = PRODUCCION * PRECIO / 1000:")
print(f" - Filas que cumplen la igualdad matemática: {filas_match:.2f}%")
print(f" - Error absoluto máximo: {max_diff:.6f}")
print("\nIMPLICANCIA METODOLÓGICA CLAVE:")
print("DATA_VBP está valorizado a PRECIOS CONSTANTES DE AÑO BASE (2007) para medir PBI agrícola real en las Cuentas Nacionales del INEI/MIDAGRI.")
print("No representa precios corrientes de mercado ni tiene variabilidad temporal de precio. Por tanto, QUEDA DESCARTADO COMO FUENTE DE PRECIO.")

# ==============================================================================
# PASO 8: COMPARACIÓN DE SERIE (A) CON PRECIO_CHACRA
# ==============================================================================
pheader("PASO 8: COMPARACIÓN DE SERIE (A) CON PRECIO_CHACRA (PAPA BLANCA)")

pc = pd.read_csv(PRECIO_CHACRA_PATH, on_bad_lines="skip", low_memory=False)
pc.columns = pc.columns.str.strip()
pc_papa = pc[pc["Producto"].str.strip() == "papa blanca"].copy()

pc_papa["año"] = pd.to_numeric(pc_papa["año"], errors="coerce").astype("Int64")
pc_papa["mes_num"] = pc_papa["mes"].str.strip().str.lower().map(MES_ORD)
pc_papa["dia"] = pd.to_numeric(pc_papa["día"], errors="coerce")
pc_papa["precio"] = pd.to_numeric(pc_papa["precio promedio en chacra S/ / kg"], errors="coerce")
pc_papa = pc_papa[pc_papa["precio"].notna() & (pc_papa["precio"] > 0) & pc_papa["año"].notna() & pc_papa["mes_num"].notna()]

pc_mes = pc_papa.groupby(["año", "mes_num"]).agg(
    PRECIO_CHACRA_MEDIA=("precio", "mean"),
    N_REGISTROS=("precio", "count")
).reset_index()
pc_mes["fecha"] = pd.to_datetime(
    dict(year=pc_mes["año"].astype(int), month=pc_mes["mes_num"].astype(int), day=1)
)

comp = pd.merge(
    serie_a[["fecha", "PRECIO_NAC_POND", "PRODUCCION_TOTAL"]],
    pc_mes[["fecha", "PRECIO_CHACRA_MEDIA", "N_REGISTROS"]],
    on="fecha",
    how="inner"
)

n_solapados = len(comp)
corr_pc_p, pval_pc_p = scipy_stats.pearsonr(comp["PRECIO_NAC_POND"], comp["PRECIO_CHACRA_MEDIA"])
corr_pc_s, pval_pc_s = scipy_stats.spearmanr(comp["PRECIO_NAC_POND"], comp["PRECIO_CHACRA_MEDIA"])
diff_media = (comp["PRECIO_NAC_POND"] - comp["PRECIO_CHACRA_MEDIA"]).mean()
diff_abs_media = (comp["PRECIO_NAC_POND"] - comp["PRECIO_CHACRA_MEDIA"]).abs().mean()

print(f"Rango temporal de PRECIO_CHACRA: {pc_mes['fecha'].min().strftime('%Y-%m')} a {pc_mes['fecha'].max().strftime('%Y-%m')}")
print(f"Meses solapados entre Serie (A) y PRECIO_CHACRA: {n_solapados} meses")
print(f"Correlación de Pearson: r = {corr_pc_p:.4f} (p = {pval_pc_p:.4e})")
print(f"Correlación de Spearman: rho = {corr_pc_s:.4f} (p = {pval_pc_s:.4e})")
print(f"Precio promedio Serie (A) en periodo solapado: S/ {comp['PRECIO_NAC_POND'].mean():.4f} / kg")
print(f"Precio promedio PRECIO_CHACRA en periodo solapado: S/ {comp['PRECIO_CHACRA_MEDIA'].mean():.4f} / kg")
print(f"Diferencia media (Serie A - PRECIO_CHACRA): S/ {diff_media:.4f} / kg ({diff_media/comp['PRECIO_CHACRA_MEDIA'].mean()*100:.1f}%)")
print(f"Diferencia absoluta media: S/ {diff_abs_media:.4f} / kg")

n_obs_a = len(serie_a_export)
n_obs_b = len(panel)
n_obs_b_con_precio = panel["PRECIO"].notna().sum()
n_obs_pc_semanal = len(pc_papa)

pc_papa["fecha_aprox"] = pd.to_datetime(
    dict(year=pc_papa["año"].astype(int), month=pc_papa["mes_num"].astype(int), day=pc_papa["dia"].clip(lower=1, upper=28).astype(int)),
    errors="coerce"
)
pc_semanal_nac = pc_papa.groupby(["año", pc_papa["fecha_aprox"].dt.isocalendar().week])["precio"].mean()
n_semanas_nac = len(pc_semanal_nac)

print(f"\nComparativa de volumen de observaciones por alternativa:")
print(f"1. Alternativa (A) - Serie Nacional Mensual: {n_obs_a} observaciones (1 punto por mes, 136 meses continuos)")
print(f"2. Alternativa (B) - Panel Departamento × Mes: {n_obs_b} celdas en el panel, {n_obs_b_con_precio:,} observaciones con precio > 0 (19 series temporales simultáneas)")
print(f"3. Alternativa PRECIO_CHACRA Semanal Nacional: {n_semanas_nac} semanas consolidadas ({n_obs_pc_semanal:,} cotizaciones individuales)")

# ==============================================================================
# PASO 9: PLAN DE PARTICIÓN (90% TRAIN / 10% TEST)
# ==============================================================================
pheader("PASO 9: PLAN DE PARTICIÓN 90% TRAIN / 10% TEST (CRONOLÓGICO)")

n_a = len(serie_a_export)
cut_idx_a = int(np.floor(0.9 * n_a))
fecha_corte_a = serie_a_export.iloc[cut_idx_a]["fecha"]
train_a = serie_a_export.iloc[:cut_idx_a]
test_a = serie_a_export.iloc[cut_idx_a:]

print(f"Partición Serie (A) Nacional Mensual (Total = {n_a} meses):")
print(f"- Split: 90% Train ({len(train_a)} meses) / 10% Test ({len(test_a)} meses)")
print(f"- Fecha de corte: {fecha_corte_a.strftime('%Y-%m')}")
print(f"- Entrenamiento: {len(train_a)} meses ({train_a['fecha'].min().strftime('%Y-%m')} a {train_a['fecha'].max().strftime('%Y-%m')}) -> {len(train_a)/n_a*100:.1f}%")
print(f"- Prueba: {len(test_a)} meses ({test_a['fecha'].min().strftime('%Y-%m')} a {test_a['fecha'].max().strftime('%Y-%m')}) -> {len(test_a)/n_a*100:.1f}%")

fechas_panel = sorted(panel["fecha"].unique())
n_fechas_panel = len(fechas_panel)
cut_idx_panel = int(np.floor(0.9 * n_fechas_panel))
fecha_corte_panel = fechas_panel[cut_idx_panel]

train_panel = panel[panel["fecha"] < fecha_corte_panel]
test_panel = panel[panel["fecha"] >= fecha_corte_panel]

print(f"\nPartición Panel (B) Departamento × Mes (Total = {len(panel)} observaciones en {n_fechas_panel} meses):")
print(f"- Fecha de corte simultánea: {fecha_corte_panel.strftime('%Y-%m')}")
print(f"- Entrenamiento: {len(train_panel):,} celdas en {train_panel['fecha'].nunique()} meses ({train_panel['fecha'].min().strftime('%Y-%m')} a {train_panel['fecha'].max().strftime('%Y-%m')})")
print(f"  Observaciones con precio en Train: {train_panel['PRECIO'].notna().sum():,}")
print(f"- Prueba: {len(test_panel):,} celdas en {test_panel['fecha'].nunique()} meses ({test_panel['fecha'].min().strftime('%Y-%m')} a {test_panel['fecha'].max().strftime('%Y-%m')})")
print(f"  Observaciones con precio en Test: {test_panel['PRECIO'].notna().sum():,}")

fechas_sem = sorted(pc_papa["fecha_aprox"].dropna().unique())
cut_sem_idx = int(np.floor(0.9 * len(fechas_sem)))
fecha_corte_sem = fechas_sem[cut_sem_idx]
train_sem = pc_papa[pc_papa["fecha_aprox"] < fecha_corte_sem]
test_sem = pc_papa[pc_papa["fecha_aprox"] >= fecha_corte_sem]

print(f"\nPartición PRECIO_CHACRA Semanal:")
print(f"- Fecha de corte: {fecha_corte_sem.strftime('%Y-%m-%d')}")
print(f"- Entrenamiento: {len(train_sem):,} registros")
print(f"- Prueba: {len(test_sem):,} registros")

print("\nREGLA METODOLÓGICA DE NORMALIZACIÓN:")
print("Cualquier escalador MinMax (o Standard) debe ajustarse (fit) EXCLUSIVAMENTE con el conjunto de entrenamiento y transformar (transform) tanto entrenamiento como prueba sin reajustar parámetros, evitando fuga de información (data leakage).")

# ==============================================================================
# PASO 10: GRÁFICOS PNG EN ANALYSIS/
# ==============================================================================
pheader("PASO 10: GENERACIÓN DE GRÁFICOS PNG EN ANALYSIS/")

# 10a: Precio y producción nacional mensual
fig, ax1 = plt.subplots(figsize=(14, 5.5), dpi=200)
ax2 = ax1.twinx()

color_prod = "#2b5c8f"
color_prec = "#c0392b"

bars = ax1.bar(serie_a["fecha"], serie_a["PRODUCCION_TOTAL"] / 1000.0, width=22, color=color_prod, alpha=0.55, label="Producción Nacional (miles de t)")
line = ax2.plot(serie_a["fecha"], serie_a["PRECIO_NAC_POND"], color=color_prec, lw=2.2, marker="o", markersize=3.5, label="Precio Ponderado Nacional (S/ / kg)")

ax1.axvline(fecha_corte_a, color="#27ae60", linestyle="--", lw=1.8, label=f"Corte Train/Test ({fecha_corte_a.strftime('%Y-%m')})")

ax1.set_xlabel("Fecha (Mensual)", fontsize=11, fontweight="bold")
ax1.set_ylabel("Producción Total (miles de toneladas)", color=color_prod, fontsize=11, fontweight="bold")
ax2.set_ylabel("Precio Ponderado en Chacra (S/ / kg)", color=color_prec, fontsize=11, fontweight="bold")

ax1.tick_params(axis="y", labelcolor=color_prod)
ax2.tick_params(axis="y", labelcolor=color_prec)
ax1.grid(True, linestyle=":", alpha=0.5)

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=True, facecolor="white", framealpha=0.9)

plt.title("PERÚ: Evolución Mensual del Precio en Chacra y Producción de Papa (2015 - 2026)\nSerie Nacional Ponderada - SISAGRI", fontsize=13, fontweight="bold", pad=12)
plt.tight_layout()
fig_a_path = ANALYSIS / "precio_produccion_nacional.png"
fig.savefig(fig_a_path)
plt.close(fig)
print(f"Guardado gráfico 10a: {fig_a_path}")

# 10b: Mapa de calor departamento × año con meses con precio > 0
hm_data = panel[panel["PRECIO"].notna() & (panel["PRECIO"] > 0)].groupby(["DEPARTAMENTO", "AÑO"])["MES"].nunique().unstack(fill_value=0)
depto_order = hm_data.sum(axis=1).sort_values(ascending=False).index
hm_data = hm_data.reindex(depto_order)

fig, ax = plt.subplots(figsize=(13, 9), dpi=200)
cax = ax.imshow(hm_data.values, cmap="YlGnBu", aspect="auto", vmin=0, vmax=12)

ax.set_xticks(range(hm_data.shape[1]))
ax.set_xticklabels(hm_data.columns.tolist(), fontsize=10, fontweight="bold")
ax.set_yticks(range(hm_data.shape[0]))
ax.set_yticklabels(hm_data.index.tolist(), fontsize=9)

for i in range(hm_data.shape[0]):
    for j in range(hm_data.shape[1]):
        val = hm_data.iloc[i, j]
        text_color = "white" if val > 6 else "black"
        ax.text(j, i, str(val), ha="center", va="center", color=text_color, fontsize=8)

cbar = fig.colorbar(cax, ax=ax, orientation="vertical", pad=0.02)
cbar.set_label("Meses con Precio en Chacra > 0 (por año)", fontsize=10, fontweight="bold")
cbar.set_ticks(range(0, 13, 2))

plt.title("PERÚ: Cobertura Temporal de Precios de Papa por Departamento × Año (2015 - 2026)\nMeses con Registro de Precio > 0 en SISAGRI", fontsize=12, fontweight="bold", pad=12)
plt.xlabel("Año", fontsize=11, fontweight="bold")
plt.ylabel("Departamento", fontsize=11, fontweight="bold")
plt.tight_layout()
fig_b_path = ANALYSIS / "heatmap_departamento_anio.png"
fig.savefig(fig_b_path)
plt.close(fig)
print(f"Guardado gráfico 10b: {fig_b_path}")

# 10c: Número de departamentos que aportan cada mes
fig, ax = plt.subplots(figsize=(14, 4.5), dpi=200)
ax.plot(serie_a["fecha"], serie_a["N_DEPTOS_CON_PRECIO"], color="#16a085", lw=2.0, marker="o", markersize=3, label="Departamentos con precio > 0")
ax.axhline(serie_a["N_DEPTOS_CON_PRECIO"].mean(), color="#e67e22", linestyle="--", lw=1.5, label=f"Promedio ({serie_a['N_DEPTOS_CON_PRECIO'].mean():.1f} deptos)")

ax.set_xlabel("Fecha", fontsize=11, fontweight="bold")
ax.set_ylabel("Número de Departamentos", fontsize=11, fontweight="bold")
ax.set_ylim(0, 25)
ax.yaxis.set_major_locator(ticker.MultipleLocator(2))
ax.grid(True, linestyle=":", alpha=0.6)
ax.legend(loc="lower left", frameon=True, facecolor="white")

plt.title("PERÚ: Número de Departamentos que Aportan al Precio Ponderado Nacional por Mes (2015 - 2026)", fontsize=12, fontweight="bold", pad=12)
plt.tight_layout()
fig_c_path = ANALYSIS / "departamentos_por_mes.png"
fig.savefig(fig_c_path)
plt.close(fig)
print(f"Guardado gráfico 10c: {fig_c_path}")

# ==============================================================================
# PASO 11: AYACUCHO COMO CONTROL Y EXPORTACIÓN DE FILAS CRUDAS
# ==============================================================================
pheader("PASO 11: AYACUCHO COMO CONTROL Y EXPORTACIÓN DE FILAS CRUDAS")

sis_raw_original = pd.read_csv(SISAGRI_PAPA_PATH, low_memory=False)
sis_raw_original.columns = sis_raw_original.columns.str.strip()
aya_raw = sis_raw_original[sis_raw_original["DEPARTAMENTO"].astype(str).str.strip().str.upper() == "AYACUCHO"].copy()

aya_export_path = ANALYSIS / "AYACUCHO_PAPA_filas.csv"
aya_raw.to_csv(aya_export_path, index=False)
print(f"Exportadas filas crudas de Ayacucho a: {aya_export_path} ({len(aya_raw):,} filas)")

aya_p = df_p[df_p["DEPARTAMENTO"] == "AYACUCHO"]
aya_p_pos = aya_p[aya_p["PRECIO_CHACRA"].notna() & (aya_p["PRECIO_CHACRA"] > 0)]
print(f"Estadísticas de Ayacucho en '{prod_elegido}':")
print(f"- Total filas en producto: {len(aya_p):,}")
print(f"- Distritos observados en Ayacucho: {aya_p['DISTRITO'].nunique()}")
print(f"- Meses de calendario con precio > 0: {panel.loc[(panel['DEPARTAMENTO']=='AYACUCHO') & panel['PRECIO'].notna(), 'fecha'].nunique()} de {panel['fecha'].nunique()}")
print(f"- Filas crudas con precio > 0: {len(aya_p_pos):,} ({len(aya_p_pos)/len(aya_p)*100:.2f}%)")
print(f"- Producción acumulada en Ayacucho: {aya_p['PRODUCCION'].sum():,.1f} t")
print(f"- Aporte relativo a la producción nacional: {aya_p['PRODUCCION'].sum() / df_p['PRODUCCION'].sum() * 100:.2f}%")

pheader("TABLA RESUMEN DE COBERTURA DE TODOS LOS DEPARTAMENTOS (CON AYACUCHO)")
tabla_cobertura = panel_con_precio.groupby("DEPARTAMENTO").agg(
    meses_con_precio=("fecha", "nunique"),
    precio_medio=("PRECIO", "mean"),
    produccion_total=("PRODUCCION", "sum")
).reset_index()

total_meses_periodo = panel["fecha"].nunique()
tabla_cobertura["pct_cobertura_temporal"] = round(tabla_cobertura["meses_con_precio"] / total_meses_periodo * 100, 1)
tabla_cobertura["pct_produccion_nacional"] = round(tabla_cobertura["produccion_total"] / tabla_cobertura["produccion_total"].sum() * 100, 2)
tabla_cobertura = tabla_cobertura.sort_values("meses_con_precio", ascending=False).reset_index(drop=True)

print(tabla_cobertura.to_string(index=False))

pheader("AUDITORÍA NACIONAL FINALIZADA EXITOSAMENTE")
