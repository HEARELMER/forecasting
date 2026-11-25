"""ARIMAX (SARIMAX estacional semanal). Estado actualizado hasta D-1 y siete pronósticos D..D+6.

Precios regionales y clima entran con rezago de 8 días: para D+6 el dato usado es de D-2.
"""
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

import datos_modelado as dm
import metricas as me

CFG = dm.CFG['arimax']
CAL_MIN, CAL_RANGO = np.array([0, 1, 1, 0]), np.array([6, 11, 365, 1])


def exogenas(d, grupo, corte):
    """Matriz (fecha x variable): calendario sin rezago; regiones y clima rezagados y estandarizados al corte."""
    cal = (d[dm.CALENDARIO].to_numpy(float) - CAL_MIN) / CAL_RANGO
    bloques = [cal]
    ref = (d.fecha <= pd.Timestamp(corte)).to_numpy()
    lag = CFG['rezago_exogenas']
    if grupo != 'A':
        precios = d[[f'precio_{r}' for r in dm.REGIONES]].to_numpy(float)
        mu, sd = np.nanmean(precios[ref], 0), np.nanstd(precios[ref], 0)
        z = np.nan_to_num((precios - mu) / sd)
        obs = d[[f'obs_{r}' for r in dm.REGIONES]].to_numpy(float)
        bloques += [np.roll(z, lag, 0), np.roll(obs, lag, 0)]
    cols = dm.columnas_clima(grupo)
    if cols:
        c = dm.clima()[cols].to_numpy(float)
        bloques.append(np.roll((c - c[ref].mean(0)) / c[ref].std(0), lag, 0))
    x = np.concatenate(bloques, 1)
    x[:lag, cal.shape[1]:] = 0.
    return x


def ajustar(y, x):
    modelo = SARIMAX(y, exog=x, order=tuple(CFG['order']), seasonal_order=tuple(CFG['seasonal_order']),
                     trend='c', enforce_stationarity=True, enforce_invertibility=True)
    return modelo.fit(disp=False, maxiter=CFG['maxiter'], method='lbfgs')


def pronosticar_periodo(grupo, periodo):
    warnings.filterwarnings('ignore')
    corte = periodo['corte']
    d = dm.diario_imputado(corte)
    tr, ev, _ = dm.conjunto(periodo)
    y, x = d.precio_lima.to_numpy(float), exogenas(d, grupo, corte)
    idx = dm.indices_origen(d.fecha, pd.Timestamp(corte) + pd.Timedelta(days=1), periodo['fin'])
    ultimo_ajuste = int(d.fecha.searchsorted(pd.Timestamp(corte), side='right'))
    res, desde, preds, convergio = None, None, [], []
    for i in idx:
        if res is None or i - desde >= CFG['reestimar_cada']:
            res = ajustar(y[:i], x[:i])
            desde = i
            convergio.append(bool(res.mle_retvals.get('converged', False)))
        elif i > desde:
            res = res.extend(y[i - 1:i], exog=x[i - 1:i])
        preds.append(res.forecast(dm.H, exog=x[i:i + dm.H]))
    return me.tabla(ev, np.vstack(preds), 'ARIMAX', grupo, periodo['nombre']), convergio


def _tarea(args):
    return args[0], args[1]['nombre'], pronosticar_periodo(*args)


def correr(grupos=None, procesos=6):
    tareas = [(g, p) for g in grupos or dm.CFG['grupos'] for p in dm.periodos()]
    salidas, conv = [], []
    with ProcessPoolExecutor(procesos) as ex:
        for g, nombre, (tabla, c) in ex.map(_tarea, tareas):
            salidas.append(tabla)
            conv.append(dict(grupo=g, periodo=nombre, ajustes=len(c), convergieron=int(sum(c))))
            print('ARIMAX', g, nombre, conv[-1]['convergieron'], '/', len(c), flush=True)
    base = [me.tabla(*_ref(p)) for p in dm.periodos()]
    return pd.concat(salidas + base, ignore_index=True), pd.DataFrame(conv)


def _ref(p):
    _, ev, _ = dm.conjunto(p)
    return ev, me.persistencia(ev), 'Persistencia', 'ref', p['nombre']
