"""XGBoost dedicado: un modelo por paso del horizonte (D+1 … D+7); cada uno predice el cambio frente al último precio."""
import warnings

import numpy as np
import pandas as pd
import xgboost as xgb

import datos_modelado as dm
import metricas as me
import modelo_xgboost as base

CFG = dm.CFG['xgboost']
NOMBRE = 'XGBoost dedicado'


def _params(semilla):
    return dict(objective='reg:absoluteerror', max_depth=CFG['max_depth'], learning_rate=CFG['learning_rate'],
                subsample=CFG['subsample'], colsample_bytree=CFG['colsample_bytree'], random_state=semilla,
                tree_method='hist', n_jobs=4)


def _bloque(x, paso, n):
    return x[paso * n:(paso + 1) * n]


def _elegir(xa, ya, xv, yv, semilla):
    """Número de árboles con parada temprana sobre la validación interna (nunca sobre la evaluación)."""
    ok, okv = np.isfinite(ya), np.isfinite(yv)
    m = xgb.XGBRegressor(n_estimators=CFG['n_estimators'], early_stopping_rounds=CFG['early_stopping'], **_params(semilla))
    m.fit(xa[ok], ya[ok], eval_set=[(xv[okv], yv[okv])], verbose=False)
    return m, m.best_iteration + 1


def correr(grupos=None):
    warnings.filterwarnings('ignore')
    salidas, ajustes = [], []
    for grupo in grupos or dm.CFG['grupos']:
        for p in dm.periodos():
            partes = {s: [] for s in dm.CFG['semillas']}
            for b in dm.bloques(p):
                tr, ev, st = dm.conjunto(b)
                if not len(ev['y']):
                    continue
                internas = [(a, v, base.matriz(a, grupo, st), base.matriz(v, grupo, st)) for a, v in dm.internas(tr)]
                xtr, xev = base.matriz(tr, grupo, st), base.matriz(ev, grupo, st)
                ntr, nev = len(tr['y']), len(ev['y'])
                for s in dm.CFG['semillas']:
                    pred = np.zeros((nev, dm.H))
                    for h in range(dm.H):
                        n = int(np.median([_elegir(_bloque(xa, h, len(a['y'])), a['y'][:, h] - a['ultimo_lima'],
                                                   _bloque(xv, h, len(v['y'])), v['y'][:, h] - v['ultimo_lima'], s)[1]
                                           for a, v, xa, xv in internas]))
                        ytr = tr['y'][:, h] - tr['ultimo_lima']
                        ok = np.isfinite(ytr)
                        m = xgb.XGBRegressor(n_estimators=n, **_params(s))
                        m.fit(_bloque(xtr, h, ntr)[ok], ytr[ok], verbose=False)
                        pred[:, h] = ev['ultimo_lima'] + m.predict(_bloque(xev, h, nev))
                        ajustes.append(dict(grupo=grupo, periodo=p['nombre'], corte=b['corte'], semilla=s, paso=h, arboles=n))
                    partes[s].append(me.tabla(ev, pred, NOMBRE, grupo, p['nombre'], s))
            salidas += [x for v in partes.values() for x in v]
            print(NOMBRE, grupo, p['nombre'], flush=True)
    return pd.concat(salidas, ignore_index=True), pd.DataFrame(ajustes)
