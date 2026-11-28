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


def ajustar(xtr, ytr, xva, yva, semilla, n_arboles=None):
    ok = np.isfinite(ytr)
    if n_arboles is None:
        okv = np.isfinite(yva)
        m = xgb.XGBRegressor(n_estimators=CFG['n_estimators'], early_stopping_rounds=CFG['early_stopping'], **_params(semilla))
        m.fit(xtr[ok], ytr[ok], eval_set=[(xva[okv], yva[okv])], verbose=False)
        return m, m.best_iteration + 1
    m = xgb.XGBRegressor(n_estimators=n_arboles, **_params(semilla))
    m.fit(xtr[ok], ytr[ok], verbose=False)
    return m, n_arboles


def correr(grupos=None):
    warnings.filterwarnings('ignore')
    salidas, ajustes = [], []
    for grupo in grupos or dm.CFG['grupos']:
        arboles = {h: [] for h in range(dm.H)}
        for p in dm.periodos():
            tr, ev, st = dm.conjunto(p)
            final = p['nombre'] == 'retrospectiva'
            xtr, xev = base.matriz(tr, grupo, st), base.matriz(ev, grupo, st)
            ntr, nev = len(tr['y']), len(ev['y'])
            for s in dm.CFG['semillas']:
                pred = np.zeros((nev, dm.H))
                for h in range(dm.H):
                    ytr = tr['y'][:, h] - tr['ultimo_lima']
                    yev = ev['y'][:, h] - ev['ultimo_lima']
                    m, n = ajustar(_bloque(xtr, h, ntr), ytr, _bloque(xev, h, nev), yev, s,
                                   int(np.median(arboles[h])) if final else None)
                    if not final:
                        arboles[h].append(n)
                    pred[:, h] = ev['ultimo_lima'] + m.predict(_bloque(xev, h, nev))
                    ajustes.append(dict(grupo=grupo, periodo=p['nombre'], semilla=s, paso=h, arboles=n))
                salidas.append(me.tabla(ev, pred, NOMBRE, grupo, p['nombre'], s))
            print(NOMBRE, grupo, p['nombre'], flush=True)
    return pd.concat(salidas, ignore_index=True), pd.DataFrame(ajustes)
