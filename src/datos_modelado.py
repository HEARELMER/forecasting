"""Datos para modelar: imputación KNN causal, clima y ventanas de entrada/salida."""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from preparar_precios_canchan import agregar_calendario

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / 'configs/modelado.json').read_text())
REGIONES = ['ayacucho', 'junin', 'huanuco']
PRECIOS = ['precio_lima'] + [f'precio_{r}' for r in REGIONES]
CALENDARIO = ['dia_semana', 'mes', 'dia_del_anio', 'es_feriado']
L, H = CFG['historial'], CFG['horizonte']


@lru_cache(None)
def diario_base():
    d = pd.read_csv(ROOT / 'data/interim/cobertura_calendario_diario.csv', parse_dates=['fecha'])[['fecha'] + PRECIOS]
    d, _ = agregar_calendario(d)
    return d.drop(columns='nombre_feriado')


@lru_cache(None)
def clima():
    c = pd.read_csv(ROOT / 'data/processed/clima/clima_regional_diario.csv', parse_dates=['fecha']).set_index('fecha')
    return c.loc[diario_base().fecha]


def columnas_clima(grupo):
    cols = list(clima().columns)
    if grupo == 'C':
        return cols
    if grupo == 'Cp':
        return [c for c in cols if c.startswith('precip')]
    if grupo == 'Ct':
        return [c for c in cols if not c.startswith('precip')]
    return []


def imputar_knn(d, k, corte):
    """Rellena precios regionales con los k días más parecidos, anteriores y hasta el corte."""
    v = d[PRECIOS].to_numpy(float)
    pos_corte = int(d.fecha.searchsorted(pd.Timestamp(corte), side='right'))
    out = d.copy()
    for j, region in enumerate(REGIONES, start=1):
        out[f'obs_{region}'] = np.isfinite(v[:, j]).astype('int8')
        out[f'imp_{region}'] = np.int8(0)
        otras = [c for c in range(len(PRECIOS)) if c != j]
        for i in np.flatnonzero(np.isnan(v[:, j])):
            donantes = np.flatnonzero(np.isfinite(v[:min(i, pos_corte), j]))
            if not len(donantes):
                continue
            ok = np.isfinite(v[donantes][:, otras]) & np.isfinite(v[i, otras])
            n = ok.sum(1)
            dif = np.where(ok, v[donantes][:, otras] - v[i, otras], 0.)
            dist = np.full(len(donantes), np.inf)
            np.sqrt(len(otras) * (dif ** 2).sum(1) / np.maximum(n, 1), out=dist, where=n > 0)
            cerca = donantes[np.argsort(dist, kind='stable')[:k]][np.isfinite(np.sort(dist, kind='stable')[:k])]
            if len(cerca):
                out.loc[out.index[i], PRECIOS[j]] = v[cerca, j].mean()
                out.loc[out.index[i], f'imp_{region}'] = 1
    out['obs_lima'] = np.isfinite(v[:, 0]).astype('int8')
    return out


@lru_cache(None)
def diario_imputado(corte):
    return imputar_knn(diario_base(), CFG['k_knn'], corte)


def periodos():
    """Tres validaciones temporales y el tramo final, con su corte de ajuste."""
    lista = [dict(nombre=f['nombre'], corte=f['corte'], fin=f['fin']) for f in CFG['folds']]
    return lista + [dict(CFG['final'])]


def indices_origen(fechas, desde, hasta):
    """Origenes D con D>=desde y último objetivo D+H-1<=hasta, con contexto mínimo."""
    f = pd.DatetimeIndex(fechas)
    i = np.arange(CFG['contexto_minimo'], len(f) - H + 1)
    ok = (f[i] >= pd.Timestamp(desde)) & (f[i + H - 1] <= pd.Timestamp(hasta))
    return i[ok]


def ventanas(d, idx):
    """Entrada: D-L..D-1. Salida: precios de Lima D..D+H-1. Calendario futuro conocido."""
    pasado = idx[:, None] + np.arange(-L, 0)
    futuro = idx[:, None] + np.arange(0, H)
    reg = lambda pref: np.stack([d[f'{pref}_{r}'].to_numpy(float) for r in REGIONES], -1)
    lima = d.precio_lima.to_numpy(float)
    cal = d[CALENDARIO].to_numpy(float)
    y = lima[futuro]
    ultimo = d.precio_lima.ffill().to_numpy(float)[idx - 1]
    return dict(
        fecha_emision=d.fecha.to_numpy()[idx], fechas_objetivo=d.fecha.to_numpy()[futuro],
        y=y, mascara_y=np.isfinite(y), ultimo_lima=ultimo,
        lima_hist=lima[pasado], reg_hist=reg('precio')[pasado], obs_reg_hist=reg('obs')[pasado],
        imp_reg_hist=reg('imp')[pasado], cal_hist=cal[pasado], cal_fut=cal[futuro],
        clima_hist=clima().to_numpy(float)[pasado], clima_cols=list(clima().columns))


def conjunto(periodo):
    """Ventanas de entrenamiento y de evaluación de un periodo, sin mirar más allá del corte."""
    corte = periodo['corte']
    d = diario_imputado(corte)
    tr = ventanas(d, indices_origen(d.fecha, CFG['inicio'], corte))
    ev = ventanas(d, indices_origen(d.fecha, pd.Timestamp(corte) + pd.Timedelta(days=1), periodo['fin']))
    stats = clima().loc[:pd.Timestamp(corte)].agg(['mean', 'std'])
    return tr, ev, stats


def seleccion_clima(v, grupo, stats):
    """Canales de clima estandarizados con media y desviación hasta el corte."""
    cols = columnas_clima(grupo)
    if not cols:
        return np.zeros(v['clima_hist'].shape[:2] + (0,), np.float32)
    i = [v['clima_cols'].index(c) for c in cols]
    return ((v['clima_hist'][:, :, i] - stats.loc['mean', cols].to_numpy()) / stats.loc['std', cols].to_numpy()).astype(np.float32)
