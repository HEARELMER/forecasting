"""XGBoost directo: un modelo por grupo compartido entre los 7 pasos; predice el cambio frente al último precio."""
import warnings

import numpy as np
import pandas as pd
import xgboost as xgb

import datos_modelado as dm
import metricas as me

CFG = dm.CFG['xgboost']


def matriz(v, grupo, stats):
    n = len(v['y'])
    base = [v['lima_hist']]
    if CFG.get('semanal'):
        e = v['extra']
        sel = ['lima'] + (['reg_sem'] if grupo != 'A' else []) + (['clima_lp'] if grupo in ('C', 'Cp', 'Ct') else [])
        base += [np.stack(list(e[g].values()), 1) for g in sel]
        if grupo in ('Cp', 'Ct'):  # solo precipitación o solo temperatura/heladas
            e = e['clima_lp']
            base.pop()
            base.append(np.stack([v_ for k_, v_ in e.items() if (('_p' in k_ or 'secos' in k_) if grupo == 'Cp' else ('_t' in k_ or 'helada' in k_))], 1))
        base += [v['ultimo_lima'][:, None]]
        x = np.concatenate(base, 1).astype(np.float32)
        return np.concatenate([np.concatenate([x, v['cal_fut'][:, p, :], np.full((n, 1), p)], 1) for p in range(dm.H)], 0)
    if grupo != 'A':
        base += [v['reg_hist'].reshape(n, -1), v['obs_reg_hist'].reshape(n, -1), v['imp_reg_hist'].reshape(n, -1)]
        if v['dias_reg_hist'] is not None:
            base += [v['dias_reg_hist'][:, -1, :]]
    if CFG.get('variables_extra'):
        e = v['extra']
        grupos = ['lima'] + (['reg'] if grupo != 'A' else []) + (['clima_p'] if grupo in ('C', 'Cp') else []) + (['clima_t'] if grupo in ('C', 'Ct') else [])
        base += [np.stack(list(e[g].values()), 1) for g in grupos if e[g]]
    base += [dm.seleccion_clima(v, grupo, stats).reshape(n, -1), v['ultimo_lima'][:, None]]
    x = np.concatenate(base, 1).astype(np.float32)
    filas = [np.concatenate([x, v['cal_fut'][:, p, :], np.full((n, 1), p)], 1) for p in range(dm.H)]
    return np.concatenate(filas, 0)


def objetivo(v):
    return np.concatenate([v['y'][:, p] - v['ultimo_lima'] for p in range(dm.H)])


def ajustar(tr, va, grupo, stats, semilla, n_arboles=None):
    x, y = matriz(tr, grupo, stats), objetivo(tr)
    ok = np.isfinite(y)
    params = dict(objective='reg:absoluteerror', max_depth=CFG['max_depth'], learning_rate=CFG['learning_rate'],
                  subsample=CFG['subsample'], colsample_bytree=CFG['colsample_bytree'], random_state=semilla,
                  tree_method='hist', n_jobs=4)
    if n_arboles is None:
        xv, yv = matriz(va, grupo, stats), objetivo(va)
        okv = np.isfinite(yv)
        m = xgb.XGBRegressor(n_estimators=CFG['n_estimators'], early_stopping_rounds=CFG['early_stopping'], **params)
        m.fit(x[ok], y[ok], eval_set=[(xv[okv], yv[okv])], verbose=False)
        return m, m.best_iteration + 1
    m = xgb.XGBRegressor(n_estimators=n_arboles, **params)
    m.fit(x[ok], y[ok], verbose=False)
    return m, n_arboles


def predecir(m, v, grupo, stats):
    cambio = m.predict(matriz(v, grupo, stats)).reshape(dm.H, -1).T
    return v['ultimo_lima'][:, None] + cambio


def correr(grupos=None):
    warnings.filterwarnings('ignore')
    salidas, ajustes = [], []
    for grupo in grupos or dm.CFG['grupos']:
        arboles = []
        for p in dm.periodos():
            tr, ev, st = dm.conjunto(p)
            final = p['nombre'] == 'retrospectiva'
            for s in dm.CFG['semillas']:
                m, n = ajustar(tr, ev, grupo, st, s, int(np.median(arboles)) if final else None)
                if not final:
                    arboles.append(n)
                salidas.append(me.tabla(ev, predecir(m, ev, grupo, st), 'XGBoost', grupo, p['nombre'], s))
                ajustes.append(dict(grupo=grupo, periodo=p['nombre'], semilla=s, arboles=n))
            print('XGBoost', grupo, p['nombre'], flush=True)
    return pd.concat(salidas, ignore_index=True), pd.DataFrame(ajustes)
