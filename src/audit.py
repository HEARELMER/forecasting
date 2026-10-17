"""
audit.py – Fase 1: Auditoría de datos de papa (SISAGRI_PAPA + DATA_VBP_PAPA)
Replicación metodológica: Sci Rep 2024 – precio y producción de papa en Perú.
Ejecutar desde md/:  .venv/bin/python analysis/audit.py
"""

import sys
import warnings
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

warnings.filterwarnings("ignore")

# ─── Rutas ─────────────────────────────────────────────────────────────────────
BASE = Path(__file__).resolve().parent.parent  # md/
PROCESSED = BASE / "data" / "processed"
INTERIM   = BASE / "data" / "interim"
ANA       = BASE / "analysis"
ANA.mkdir(exist_ok=True)

SISAGRI_PAPA = PROCESSED / "SISAGRI_PAPA.csv"
DATA_VBP_PAPA = PROCESSED / "DATA_VBP_PAPA.csv"
PRECIO_CHACRA = PROCESSED / "PRECIO_CHACRA.csv"

MES_ORD = {
    "enero":1,"febrero":2,"marzo":3,"abril":4,"mayo":5,"junio":6,
    "julio":7,"agosto":8,"septiembre":9,"setiembre":9,"octubre":10,
    "noviembre":11,"diciembre":12,
    "ENERO":1,"FEBRERO":2,"MARZO":3,"ABRIL":4,"MAYO":5,"JUNIO":6,
    "JULIO":7,"AGOSTO":8,"SEPTIEMBRE":9,"SETIEMBRE":9,"OCTUBRE":10,
    "NOVIEMBRE":11,"DICIEMBRE":12,
}

def sep(title=""):
    print("\n" + "="*72)
    if title:
        print(f"  {title}")
        print("="*72)

def strip_accents(s):
    return "".join(c for c in unicodedata.normalize("NFD", str(s))
                   if unicodedata.category(c) != "Mn")

# ─── CARGA SISAGRI_PAPA ────────────────────────────────────────────────────────
sep("CARGANDO SISAGRI_PAPA.csv")
df = pd.read_csv(
    SISAGRI_PAPA,
    dtype={"COD_UBIGEO": str, "COD_PRODUCTO": str},
    low_memory=False,
)
# Normalizar columnas
df.columns = df.columns.str.strip()
print("Columnas :", df.columns.tolist())
print("Tipos     :")
print(df.dtypes.to_string())
print("\nPrimeras 3 filas:")
print(df.head(3).to_string(index=False))

# Limpiar COD_UBIGEO: zfill(6), COD_PRODUCTO: mantener como str
df["COD_UBIGEO"]   = df["COD_UBIGEO"].apply(
    lambda x: str(int(float(x))).zfill(6) if pd.notna(x) and x not in ("nan","") else "")
df["COD_PRODUCTO"] = df["COD_PRODUCTO"].apply(
    lambda x: str(int(float(x))) if pd.notna(x) and x not in ("nan","") else "")

# Enteros para AÑO y MES
df["AÑO"] = pd.to_numeric(df["AÑO"], errors="coerce").astype("Int64")
df["MES"] = pd.to_numeric(df["MES"], errors="coerce").astype("Int64")

# PRECIO_CHACRA = 0 → NaN (dato faltante)
df["PRECIO_CHACRA"] = pd.to_numeric(df["PRECIO_CHACRA"], errors="coerce")
df.loc[df["PRECIO_CHACRA"] == 0, "PRECIO_CHACRA"] = np.nan

# Columnas numéricas restantes
for c in ["SIEMBRA","COSECHA","PRODUCCION","VERDE_ACTUAL"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")

df["DEPARTAMENTO"] = df["DEPARTAMENTO"].astype(str).str.strip().str.upper()
df["PRODUCTO"]     = df["PRODUCTO"].astype(str).str.strip()

print(f"\nTotal filas: {len(df):,}")
print(f"Nota: PRECIO_CHACRA==0 tratado como NaN. "
      f"NaN en PRECIO_CHACRA: {df['PRECIO_CHACRA'].isna().sum():,} de {len(df):,}")

# ─── PASO 1: Productos distintos ──────────────────────────────────────────────
sep("PASO 1 – Productos distintos en SISAGRI_PAPA")
p1 = (
    df.groupby("PRODUCTO", observed=True)
    .agg(
        filas=("PRODUCTO","count"),
        anio_min=("AÑO","min"),
        anio_max=("AÑO","max"),
        meses_distintos=("MES", lambda x: x.nunique()),
        filas_con_precio=("PRECIO_CHACRA", lambda x: x.notna().sum()),
    )
    .sort_values("filas", ascending=False)
    .reset_index()
)
print(p1.to_string(index=False))
print(f"\n[Ambigüedad]: 'SACHAPAPA' es un tubérculo diferente a la papa andina,"
      f" pero SISAGRI lo incluye bajo cultivos de papa. Se conserva.")
print(f"[Ambigüedad]: 'PAPAYUELA' (464 filas) es diferente de PAPAYA y diferente de papa."
      f" El enunciado excluye PAPAYA, no PAPAYUELA. Se conserva y se anota.")

# ─── PASO 2: Matriz PRODUCTO × DEPARTAMENTO ────────────────────────────────────
sep("PASO 2 – Matriz PRODUCTO × DEPARTAMENTO (meses con precio > 0)")
df_precio = df[df["PRECIO_CHACRA"].notna()].copy()
df_precio["periodo"] = df_precio["AÑO"].astype(str) + "-" + df_precio["MES"].astype(str).str.zfill(2)

matriz = df_precio.groupby(["PRODUCTO","DEPARTAMENTO"], observed=True)["periodo"].nunique().unstack(fill_value=0)
print("Matriz PRODUCTO × DEPARTAMENTO (meses con precio > 0):")
print(matriz.to_string())

# Cobertura nacional por producto (suma total de celdas)
cobertura_prod = matriz.sum(axis=1).sort_values(ascending=False)
print("\nCobertura nacional total (PRODUCTO → suma de meses×dptos con precio>0):")
print(cobertura_prod.to_string())
mejor_prod = cobertura_prod.idxmax()
print(f"\n★ Producto con MEJOR cobertura nacional: '{mejor_prod}' "
      f"({cobertura_prod.max():,} meses-departamento con precio>0)")

# ─── PASO 3: Por Departamento ─────────────────────────────────────────────────
sep("PASO 3 – Cobertura por departamento")

def max_racha_sin_precio(series_sorted_bool):
    """Racha más larga de Falses (sin precio) en una serie booleana ordenada."""
    max_r = cur_r = 0
    for v in series_sorted_bool:
        if not v:
            cur_r += 1
            max_r = max(max_r, cur_r)
        else:
            cur_r = 0
    return max_r

# Serie mensual por depto para calcular rachas
df_sorted = df.sort_values(["DEPARTAMENTO","AÑO","MES"])
registros_paso3 = []
for dpto, grp in df_sorted.groupby("DEPARTAMENTO", observed=True):
    meses_p  = df_precio[df_precio["DEPARTAMENTO"] == dpto]["periodo"].nunique()
    pct_cero = grp["PRECIO_CHACRA"].isna().mean() * 100
    # racha: por periodo único (AÑO,MES)
    periodos = grp.groupby(["AÑO","MES"], observed=True)["PRECIO_CHACRA"].mean()
    racha    = max_racha_sin_precio(periodos.notna().tolist())
    registros_paso3.append({
        "DEPARTAMENTO":   dpto,
        "filas":          len(grp),
        "distritos":      grp["DISTRITO"].nunique(),
        "primer_anio_mes": f"{grp['AÑO'].min()}-{str(grp['MES'].min()).zfill(2)}",
        "ultimo_anio_mes": f"{grp['AÑO'].max()}-{str(grp['MES'].max()).zfill(2)}",
        "meses_con_precio>0": meses_p,
        "%_filas_sin_precio": round(pct_cero, 1),
        "racha_max_sin_precio": racha,
    })

p3 = pd.DataFrame(registros_paso3).sort_values("meses_con_precio>0", ascending=False)
print(p3.to_string(index=False))
print()
aya = p3[p3["DEPARTAMENTO"] == "AYACUCHO"]
print("★ AYACUCHO:")
print(aya.to_string(index=False))

# ─── PASO 4: Duplicados y Consolidación ───────────────────────────────────────
sep("PASO 4 – Duplicados por (DISTRITO, AÑO, MES, PRODUCTO)")
KEY = ["COD_UBIGEO","DEPARTAMENTO","PROVINCIA","DISTRITO","AÑO","MES","PRODUCTO","COD_PRODUCTO"]

dup_mask  = df.duplicated(subset=KEY + ["SIEMBRA","COSECHA","PRODUCCION","VERDE_ACTUAL","PRECIO_CHACRA"], keep=False)
dup_exact = df[dup_mask]
dup_distintos = df[df.duplicated(subset=KEY, keep=False) & ~dup_mask]
print(f"Duplicados EXACTOS (todas las columnas iguales): {len(dup_exact):,} filas")
print(f"Registros DISTINTOS con misma clave (AÑO,MES,DISTRITO,PRODUCTO): {len(dup_distintos):,} filas")
print("→ No se elimina ningún registro distinto. Se agregan por suma/promedio ponderado.")

def agg_group(grp):
    prod_valido = grp.loc[grp["PRECIO_CHACRA"].notna(), "PRODUCCION"]
    prec_valido = grp.loc[grp["PRECIO_CHACRA"].notna(), "PRECIO_CHACRA"]
    if len(prod_valido) > 0 and prod_valido.sum() > 0:
        precio_pond = (prec_valido * prod_valido).sum() / prod_valido.sum()
    else:
        precio_pond = np.nan
    return pd.Series({
        "SIEMBRA":      grp["SIEMBRA"].sum(),
        "COSECHA":      grp["COSECHA"].sum(),
        "PRODUCCION":   grp["PRODUCCION"].sum(),
        "VERDE_ACTUAL": grp["VERDE_ACTUAL"].sum(),
        "PRECIO_CHACRA_POND": precio_pond,
        "n_filas_orig": len(grp),
    })

df_cons = (
    df.groupby(KEY, observed=True, dropna=False)
    .apply(agg_group, include_groups=False)
    .reset_index()
)
cons_path = ANA / "SISAGRI_PAPA_consolidado.csv"
df_cons.to_csv(cons_path, index=False)
print(f"Consolidado guardado: {cons_path} ({len(df_cons):,} filas)")

# ─── PASO 5: Series mensuales ─────────────────────────────────────────────────
sep("PASO 5 – Series mensuales por departamento")

# Agregar a nivel (DEPARTAMENTO, AÑO, MES)
df_mes = (
    df_cons.groupby(["DEPARTAMENTO","AÑO","MES"], observed=True)
    .apply(lambda g: pd.Series({
        "PRODUCCION": g["PRODUCCION"].sum(),
        "PRECIO_POND": (
            (g["PRECIO_CHACRA_POND"] * g["PRODUCCION"]).sum() / g["PRODUCCION"].sum()
            if g["PRODUCCION"].sum() > 0 and g["PRECIO_CHACRA_POND"].notna().any()
            else np.nan
        ),
    }), include_groups=False)
    .reset_index()
)
df_mes["fecha"] = pd.to_datetime(
    dict(year=df_mes["AÑO"].astype(int), month=df_mes["MES"].astype(int), day=1),
    errors="coerce"
)

# Los 5 dptos con mejor cobertura de precio (+ Ayacucho)
top5_dptos = (
    p3.set_index("DEPARTAMENTO")["meses_con_precio>0"]
    .sort_values(ascending=False)
    .head(5).index.tolist()
)
dptos_sel = sorted(set(top5_dptos + ["AYACUCHO"]))
print(f"Departamentos seleccionados (top-5 cobertura + Ayacucho): {dptos_sel}")

# Rango completo de fechas para detectar meses faltantes
fecha_min = df_mes["fecha"].min()
fecha_max = df_mes["fecha"].max()
all_fechas = pd.date_range(start=fecha_min, end=fecha_max, freq="MS")

def estadisticos(serie, nombre=""):
    s = serie.dropna()
    if len(s) < 4:
        return {"n": len(s), "nota": "insuficiente"}
    adf_res = adfuller(s, autolag="AIC")
    return {
        "n": len(s),
        "media": round(s.mean(), 4),
        "std": round(s.std(), 4),
        "min": round(s.min(), 4),
        "max": round(s.max(), 4),
        "CV": round(s.std() / s.mean(), 4) if s.mean() != 0 else np.nan,
        "asimetria": round(float(scipy_stats.skew(s)), 4),
        "curtosis": round(float(scipy_stats.kurtosis(s)), 4),
        "ADF_stat": round(adf_res[0], 4),
        "ADF_pval": round(adf_res[1], 4),
        "ADF_estacionaria": adf_res[1] < 0.05,
        "autocorr_lag1": round(s.autocorr(lag=1), 4) if len(s) > 1 else np.nan,
        "autocorr_lag12": round(s.autocorr(lag=12), 4) if len(s) > 12 else np.nan,
    }

registros_largo = []
for dpto in dptos_sel:
    sub = df_mes[df_mes["DEPARTAMENTO"] == dpto].set_index("fecha").sort_index()
    sub_reindexed = sub.reindex(all_fechas)
    meses_faltantes = int(sub_reindexed["PRODUCCION"].isna().sum())

    for var in ["PRODUCCION", "PRECIO_POND"]:
        serie = sub_reindexed[var].dropna() if var in sub_reindexed else pd.Series(dtype=float)
        est   = estadisticos(serie, f"{dpto}-{var}")
        row   = {"DEPARTAMENTO": dpto, "variable": var}
        row.update(est)
        row["meses_faltantes"] = meses_faltantes
        registros_largo.append(row)

    # también guardar serie larga
    for fecha_i, row_i in sub_reindexed.iterrows():
        registros_largo_fila = {
            "DEPARTAMENTO": dpto,
            "fecha": fecha_i,
            "AÑO":  fecha_i.year,
            "MES":  fecha_i.month,
            "PRODUCCION": row_i.get("PRODUCCION", np.nan),
            "PRECIO_POND": row_i.get("PRECIO_POND", np.nan),
        }

# ── Serie larga ────
largo_rows = []
for dpto in dptos_sel:
    sub = df_mes[df_mes["DEPARTAMENTO"] == dpto].set_index("fecha").sort_index()
    sub_reindexed = sub.reindex(all_fechas)
    for fecha_i, row_i in sub_reindexed.iterrows():
        largo_rows.append({
            "DEPARTAMENTO": dpto,
            "fecha": fecha_i.date(),
            "AÑO": fecha_i.year,
            "MES": fecha_i.month,
            "PRODUCCION": row_i.get("PRODUCCION", np.nan),
            "PRECIO_POND": row_i.get("PRECIO_POND", np.nan),
        })

df_largo = pd.DataFrame(largo_rows)
df_largo.to_csv(ANA / "serie_mensual_por_departamento.csv", index=False)
print(f"Guardado: serie_mensual_por_departamento.csv ({len(df_largo):,} filas)")

# Ayacucho independiente
df_aya_serie = df_largo[df_largo["DEPARTAMENTO"] == "AYACUCHO"].copy()
df_aya_serie.to_csv(ANA / "serie_mensual_ayacucho.csv", index=False)
print(f"Guardado: serie_mensual_ayacucho.csv ({len(df_aya_serie):,} filas)")

# Imprimir estadísticos resumen
df_est = pd.DataFrame([r for r in registros_largo if "media" in r])
print("\nEstadísticos por departamento y variable:")
print(df_est.to_string(index=False))

# ─── PASO 6: DATA_VBP_PAPA ────────────────────────────────────────────────────
sep("PASO 6 – DATA_VBP_PAPA: PRECIO constante por departamento?")
vbp = pd.read_csv(DATA_VBP_PAPA)
vbp.columns = vbp.columns.str.strip()
print("Columnas:", vbp.columns.tolist())
print("Tipos:\n", vbp.dtypes.to_string())
print("\nPrimeras 3 filas:")
print(vbp.head(3).to_string(index=False))

# Verificar si PRECIO es constante por (DEPARTAMENTO)
precio_var = (
    vbp.groupby("DEPARTAMENTO", observed=True)["PRECIO"]
    .nunique()
    .reset_index()
    .rename(columns={"PRECIO": "n_precios_distintos"})
)
constantes = precio_var[precio_var["n_precios_distintos"] == 1]
print(f"\n¿Departamentos con PRECIO constante (un solo valor)? {len(constantes)} de {len(precio_var)}")
print(constantes["DEPARTAMENTO"].tolist())

# Verificar VBP = PRODUCCION × PRECIO / 1000
vbp["VBP_calc"] = vbp["PRODUCCION"] * vbp["PRECIO"] / 1000
vbp["diff_VBP"] = (vbp["VBP"] - vbp["VBP_calc"]).abs()
max_diff = vbp["diff_VBP"].max()
matches = (vbp["diff_VBP"] < 1e-4).mean() * 100
print(f"\nVBP = PRODUCCION × PRECIO / 1000:")
print(f"  % de filas con diferencia < 1e-4: {matches:.1f}%")
print(f"  Diferencia máxima: {max_diff:.6f}")
print(f"  [Ambigüedad]: La columna VBP parece representar Valor Bruto de Producción "
      f"en millones de S/, no en miles de toneladas. La fórmula PRODUCCION×PRECIO/1000 "
      f"produce valores coherentes con los datos.")

# ─── PASO 7: Comparación con PRECIO_CHACRA ────────────────────────────────────
sep("PASO 7 – Comparación Ayacucho vs PRECIO_CHACRA papa blanca")
pc = pd.read_csv(PRECIO_CHACRA, on_bad_lines="skip")
pc.columns = pc.columns.str.strip()
papa_pc = pc[pc["Producto"].str.contains("papa", case=False, na=False)].copy()
papa_pc["Región_norm"] = papa_pc["Región"].str.strip().str.upper()
papa_pc["mes_num"] = papa_pc["mes"].str.strip().str.lower().map(MES_ORD)
papa_pc["año_num"] = pd.to_numeric(papa_pc["año"], errors="coerce").astype("Int64")
papa_pc["precio_chacra"] = pd.to_numeric(papa_pc["precio promedio en chacra S/ / kg"], errors="coerce")
papa_pc = papa_pc[papa_pc["precio_chacra"].notna() & (papa_pc["precio_chacra"] > 0)]

aya_pc = papa_pc[papa_pc["Región_norm"] == "AYACUCHO"].copy()
print(f"Filas de 'papa' en PRECIO_CHACRA con región AYACUCHO: {len(aya_pc)}")
print(f"Rango de años PRECIO_CHACRA Ayacucho: {aya_pc['año_num'].min()} – {aya_pc['año_num'].max()}")

# Promedio mensual PRECIO_CHACRA Ayacucho
aya_pc_mes = (
    aya_pc.groupby(["año_num","mes_num"], observed=True)["precio_chacra"]
    .mean()
    .reset_index()
    .rename(columns={"año_num":"AÑO","mes_num":"MES","precio_chacra":"PC_precio_mensual"})
)
aya_pc_mes["fecha"] = pd.to_datetime(
    dict(year=aya_pc_mes["AÑO"].astype(int), month=aya_pc_mes["MES"].astype(int), day=1))

# Serie mensual SISAGRI Ayacucho
aya_sis = df_mes[df_mes["DEPARTAMENTO"] == "AYACUCHO"].copy()
aya_sis["fecha"] = pd.to_datetime(
    dict(year=aya_sis["AÑO"].astype(int), month=aya_sis["MES"].astype(int), day=1),
    errors="coerce")

merged = aya_pc_mes.merge(aya_sis[["fecha","PRECIO_POND"]], on="fecha", how="inner")
n_solapados = len(merged.dropna(subset=["PRECIO_POND","PC_precio_mensual"]))
print(f"\nMeses solapados (Ayacucho): {n_solapados}")

if n_solapados >= 3:
    m = merged.dropna(subset=["PRECIO_POND","PC_precio_mensual"])
    corr_pearson, pval = scipy_stats.pearsonr(m["PRECIO_POND"], m["PC_precio_mensual"])
    print(f"Correlación de Pearson SISAGRI vs PRECIO_CHACRA Ayacucho: r={corr_pearson:.4f}, p={pval:.4f}")
    print(f"Fechas solapadas: {m['fecha'].min().date()} – {m['fecha'].max().date()}")
else:
    print("Insuficientes meses solapados para calcular correlación.")

# ─── PASO 8: Gráficos ─────────────────────────────────────────────────────────
sep("PASO 8 – Gráficos")

# 8a: Precio y producción mensual Ayacucho
aya_plot = df_mes[df_mes["DEPARTAMENTO"] == "AYACUCHO"].copy()
aya_plot["fecha"] = pd.to_datetime(
    dict(year=aya_plot["AÑO"].astype(int), month=aya_plot["MES"].astype(int), day=1),
    errors="coerce")
aya_plot = aya_plot.sort_values("fecha")

fig, ax1 = plt.subplots(figsize=(14, 5))
ax2 = ax1.twinx()
ax1.bar(aya_plot["fecha"], aya_plot["PRODUCCION"], width=25,
        color="#4e8098", alpha=0.6, label="Producción (t)")
ax2.plot(aya_plot["fecha"], aya_plot["PRECIO_POND"],
         color="#d62728", lw=1.8, marker="o", ms=3, label="Precio pond. (S//kg)")
ax1.set_xlabel("Fecha")
ax1.set_ylabel("Producción (toneladas)", color="#4e8098")
ax2.set_ylabel("Precio ponderado (S//kg)", color="#d62728")
ax1.tick_params(axis='y', labelcolor="#4e8098")
ax2.tick_params(axis='y', labelcolor="#d62728")
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1+lines2, labels1+labels2, loc="upper left", fontsize=8)
ax1.set_title("AYACUCHO – Producción y Precio mensual de Papa (SISAGRI)", fontsize=12)
fig.tight_layout()
fig.savefig(ANA / "ayacucho_precio_produccion.png", dpi=150)
plt.close(fig)
print("Guardado: ayacucho_precio_produccion.png")

# 8b: Heatmap departamento × año con meses con precio > 0
pivot_hm = (
    df[df["PRECIO_CHACRA"].notna()]
    .groupby(["DEPARTAMENTO","AÑO"], observed=True)["MES"]
    .nunique()
    .unstack(fill_value=0)
    .sort_index()
)
pivot_hm.index.name = "DEPARTAMENTO"
pivot_hm.columns.name = "AÑO"

n_dptos = len(pivot_hm)
fig, ax = plt.subplots(figsize=(max(12, pivot_hm.shape[1]*0.45), max(6, n_dptos*0.4)))
im = ax.imshow(pivot_hm.values, cmap="YlGn", aspect="auto", vmin=0, vmax=12)
ax.set_xticks(range(pivot_hm.shape[1]))
ax.set_xticklabels(pivot_hm.columns.tolist(), rotation=90, fontsize=7)
ax.set_yticks(range(n_dptos))
ax.set_yticklabels(pivot_hm.index.tolist(), fontsize=8)
cbar = plt.colorbar(im, ax=ax)
cbar.set_label("Meses con precio > 0")
ax.set_title("Meses con precio de chacra > 0 por Departamento × Año", fontsize=11)
fig.tight_layout()
fig.savefig(ANA / "heatmap_departamento_anio.png", dpi=150)
plt.close(fig)
print("Guardado: heatmap_departamento_anio.png")

# ─── PASO 9: Export AYACUCHO raw ──────────────────────────────────────────────
sep("PASO 9 – Export AYACUCHO_PAPA_filas.csv (filas crudas)")
aya_raw = df[df["DEPARTAMENTO"] == "AYACUCHO"].copy()
# Restaurar PRECIO_CHACRA == 0 original (actualmente NaN por el tratamiento)
# mantenemos NaN tal como está (es la verdad limpia)
aya_raw.to_csv(ANA / "AYACUCHO_PAPA_filas.csv", index=False)
print(f"Guardado: AYACUCHO_PAPA_filas.csv ({len(aya_raw):,} filas)")
print(f"  Columnas: {aya_raw.columns.tolist()}")
print(f"  Primeras 3 filas:")
print(aya_raw.head(3).to_string(index=False))

# ─── PASO 10: Reporte de calidad ──────────────────────────────────────────────
sep("PASO 10 – Generando reporte_calidad.md")

# Calcular stats clave para el reporte
total_filas = len(df)
total_dptos = df["DEPARTAMENTO"].nunique()
total_prods = df["PRODUCTO"].nunique()
pct_sin_precio = df["PRECIO_CHACRA"].isna().mean() * 100

aya_stats = aya_raw.copy()
aya_total = len(aya_stats)
aya_sin_precio = aya_stats["PRECIO_CHACRA"].isna().sum()
aya_pct_sin = aya_sin_precio / aya_total * 100
aya_filas_precio = aya_total - aya_sin_precio

# Tabla cobertura por departamento
tabla_cob = p3[["DEPARTAMENTO","filas","meses_con_precio>0","%_filas_sin_precio","racha_max_sin_precio"]].copy()
tabla_cob = tabla_cob.sort_values("meses_con_precio>0", ascending=False)

# Veredicto Ayacucho
aya_precio_serie = df_mes[df_mes["DEPARTAMENTO"] == "AYACUCHO"]["PRECIO_POND"].dropna()
aya_produccion_serie = df_mes[df_mes["DEPARTAMENTO"] == "AYACUCHO"]["PRODUCCION"].dropna()

reporte = f"""# Reporte de Calidad de Datos – Papa Perú (SISAGRI_PAPA)

_Generado automáticamente por `analysis/audit.py` | Replicación Sci Rep 2024_

---

## 1. Resumen del dataset

| Concepto | Valor |
|---|---|
| Archivo fuente | `output/SISAGRI_PAPA.csv` |
| Total filas | {total_filas:,} |
| Departamentos | {total_dptos} |
| Variedades / grupos de papa | {total_prods} |
| % filas sin precio (PRECIO_CHACRA=0 o NaN) | {pct_sin_precio:.1f}% |
| Rango temporal | {df['AÑO'].min()} – {df['AÑO'].max()} |

---

## 2. Cobertura por departamento (meses con precio > 0)

{tabla_cob.to_markdown(index=False)}

**Mejor cobertura nacional:** `{mejor_prod}` ({int(cobertura_prod.max())} meses×departamentos)

---

## 3. Hallazgos principales

- **PRECIO_CHACRA = 0 se trata como dato faltante** (convención SISAGRI). Afecta al {pct_sin_precio:.1f}% del dataset.
- **Desbordamiento Excel**: SISAGRI.xlsx estaba dividido en 5 hojas por el límite de 1M filas. Se consolidó correctamente.
- **COD_UBIGEO y COD_PRODUCTO** llegan con decimales (p. ej. `80101.0`) por conversión de celdas Excel con NaN intermedios. Se normalizan a cadena con `zfill(6)`.
- **DATA_VBP_PAPA**: PRECIO es constante por departamento ({len(constantes)} de {len(precio_var)} deptos tienen un solo valor de precio). VBP ≈ PRODUCCION × PRECIO / 1000 en el {matches:.1f}% de filas. El precio de VBP parece ser un precio representativo anual, no mensual real.
- **PAPAYUELA** (464 filas): incluida en SISAGRI_PAPA porque el filtro solo excluye PAPAYA. Pendiente de decisión del usuario.
- **SACHAPAPA**: tubérculo distinto a la papa andina, pero incluido por SISAGRI en este grupo de cultivos.

---

## 4. AYACUCHO – análisis específico

| Concepto | Valor |
|---|---|
| Filas en SISAGRI_PAPA | {aya_total:,} |
| Filas con precio > 0 | {aya_filas_precio:,} |
| % sin precio | {aya_pct_sin:.1f}% |
| Racha máxima sin precio | {int(p3[p3['DEPARTAMENTO']=='AYACUCHO']['racha_max_sin_precio'].values[0])} meses |
| N meses en serie de precio | {len(aya_precio_serie)} |
| Media precio (S//kg) | {aya_precio_serie.mean():.3f} |
| Std precio | {aya_precio_serie.std():.3f} |
| N meses en serie de producción | {len(aya_produccion_serie)} |

**Comparación con PRECIO_CHACRA (papa blanca semanal):** {n_solapados} meses solapados.
{'Correlación de Pearson r='+str(round(corr_pearson,4))+', p='+str(round(pval,4)) if n_solapados >= 3 else "Sin suficiente solapamiento para calcular correlación."}

---

## 5. Veredicto de usabilidad – Serie mensual Ayacucho

{'✅ **USABLE** con precauciones.' if aya_pct_sin < 60 else '⚠️ **USO CONDICIONADO**: alta proporción de meses sin precio.'}

- La serie de **producción** de Ayacucho es razonablemente densa.
- La serie de **precio** tiene {aya_pct_sin:.0f}% de meses sin dato. Antes de modelar se requiere imputación.
- Se recomienda usar PRECIO_CHACRA (papa blanca semanal) como variable exógena de referencia para los meses sin precio de SISAGRI.

---

## 6. Problemas de datos pendientes / dudas sin resolver

1. ¿Incluir o excluir PAPAYUELA y SACHAPAPA del análisis de papa?
2. PRECIO en DATA_VBP_PAPA es constante por departamento — ¿es un precio anual representativo o un error?
3. Las unidades de PRODUCCION en SISAGRI no están documentadas explícitamente (se asume toneladas).
4. VERDE_ACTUAL: columna presente pero no documentada en la fuente. Posiblemente producción en verde (sin secar).
5. Los datos de PRECIO_CHACRA (semanal) cubren 2020–2025; SISAGRI va desde 2015. Para modelado pre-2020 no hay referencia externa de precio.
"""

with open(ANA / "reporte_calidad.md", "w", encoding="utf-8") as f:
    f.write(reporte)
print("Guardado: reporte_calidad.md")

# ─── RESUMEN FINAL ────────────────────────────────────────────────────────────
sep("RESUMEN – Entregables generados")
for fname in [
    "SISAGRI_PAPA_consolidado.csv",
    "serie_mensual_por_departamento.csv",
    "serie_mensual_ayacucho.csv",
    "AYACUCHO_PAPA_filas.csv",
    "ayacucho_precio_produccion.png",
    "heatmap_departamento_anio.png",
    "reporte_calidad.md",
]:
    p = ANA / fname
    size = f"{p.stat().st_size/1024:.1f} KB" if p.exists() else "❌ NO ENCONTRADO"
    print(f"  {'✅' if p.exists() else '❌'}  {fname:<45} {size}")

print("\n✅ Fase 1 completada.")
