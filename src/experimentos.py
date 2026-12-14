"""Experimentos de sensibilidad. Uso: python src/experimentos.py imputacion | efecto_imputacion | escenarios | horizontes H L"""
import sys
import warnings

import numpy as np
import pandas as pd
from scipy import stats

import datos_modelado as dm

SALIDA = dm.ROOT / 'reports/resultados/experimentos'
CORTE = '2024-06-18'


def imputacion(semilla=0, fraccion=.15):
    """Esconde el 15 % de los precios regionales observados (2018 al corte) y mide qué tan bien se reconstruyen."""
    from statsmodels.tsa.statespace.structural import UnobservedComponents as UC
    d0 = dm.limpiar_atipicos(dm.diario_base(), CORTE).reset_index(drop=True)
    rng = np.random.default_rng(semilla)
    n = int((d0.fecha <= CORTE).sum())
    filas = []
    for region in dm.REGIONES:
        c = f'precio_{region}'
        ok = np.flatnonzero(d0[c].notna().to_numpy() & (d0.fecha >= '2018-01-01').to_numpy() & (d0.fecha <= CORTE).to_numpy())
        idx = rng.choice(ok, int(fraccion * len(ok)), replace=False)
        d = d0.copy()
        d.loc[idx, c] = np.nan
        real = d0.loc[idx, c].to_numpy()
        params = UC(d[c].to_numpy()[:n], level='local level').fit(disp=False).params
        metodos = {
            'KNN (k=10)': dm.imputar_knn(d, dm.CFG['k_knn'], CORTE).loc[idx, c].to_numpy(),
            'Último valor observado': d[c].ffill().to_numpy()[idx],
            'Kalman, filtro causal': UC(d[c].to_numpy(), level='local level').smooth(params).filtered_state[0][idx],
            'Interpolación lineal (usa el futuro)': d[c].interpolate(limit_area='inside').to_numpy()[idx],
        }
        for nombre, p in metodos.items():
            v = np.isfinite(p) & np.isfinite(real)
            filas.append(dict(region=region, metodo=nombre, n=int(v.sum()), MAE=np.abs(p[v] - real[v]).mean(),
                              RMSE=np.sqrt(((p[v] - real[v]) ** 2).mean())))
    t = pd.DataFrame(filas)
    t.to_csv(SALIDA / 'imputacion_enmascarada.csv', index=False)
    print(t.pivot(index='metodo', columns='region', values='MAE').round(4))


def dm_test(d, h):
    """Diebold-Mariano con varianza HAC (rezago h) y corrección de Harvey; d = pérdida del modelo - pérdida de la referencia."""
    d = np.asarray(d)
    T, m = len(d), d.mean()
    g = [((d[k:] - m) * (d[:T - k] - m)).sum() / T for k in range(h + 1)]
    s = m / np.sqrt(max((g[0] + 2 * sum(g[1:])) / T, 1e-18))
    s *= np.sqrt(max((T + 1 - 2 * h + h * (h - 1) / T) / T, 1e-9))
    return 2 * (1 - stats.t.cdf(abs(s), T - 1))


def horizontes(H, L, grupos=('A', 'Ct', 'C')):
    """XGBoost dedicado y NBEATSx con horizonte H y historial L, frente a la persistencia."""
    dm.CFG['horizonte'], dm.H, dm.CFG['historial'], dm.L = H, H, L, L
    import metricas as me
    import modelo_nbeatsx as nb
    import modelo_xgboost_dedicado as xd
    warnings.filterwarnings('ignore')
    grupos = list(grupos)
    px, _ = xd.correr(grupos)
    pn, _ = nb.correr(grupos, guardar_modelos=False)
    pers = pd.concat([me.tabla(dm.conjunto(p)[1], me.persistencia(dm.conjunto(p)[1]), 'Persistencia', 'ref', p['nombre'])
                      for p in dm.periodos()])
    P = pd.concat([px, pn[pn.modelo == 'NBEATSx']]).dropna(subset=['real'])
    pers = pers.dropna(subset=['real']).rename(columns={'prediccion': 'persistencia'})[['periodo', 'origen', 'paso', 'persistencia']]
    llave = ['modelo', 'grupo', 'periodo', 'origen', 'paso', 'real']
    P = P.groupby(llave, as_index=False).prediccion.mean().merge(pers, on=['periodo', 'origen', 'paso'])
    P['fase'] = np.where(P.periodo.eq('retrospectiva'), 'retrospectiva', 'validacion')
    P['e_modelo'], P['e_pers'] = (P.real - P.prediccion).abs(), (P.real - P.persistencia).abs()
    resumen, por_paso = [], []
    for (modelo, grupo, fase), g in P.groupby(['modelo', 'grupo', 'fase']):
        ultimo = g[g.paso == H - 1].sort_values('origen')
        resumen.append(dict(H=H, L=L, modelo=modelo, grupo=grupo, fase=fase, MAE=g.e_modelo.mean(), MAE_persistencia=g.e_pers.mean(),
                            mejora_pct=100 * (1 - g.e_modelo.mean() / g.e_pers.mean()),
                            mejora_pct_ultimo_dia=100 * (1 - ultimo.e_modelo.mean() / ultimo.e_pers.mean()),
                            p_DM_ultimo_dia=dm_test(ultimo.e_modelo - ultimo.e_pers, max(H - 1, 1))))
        for paso, q in g.groupby('paso'):
            q = q.sort_values('origen')
            por_paso.append(dict(H=H, L=L, modelo=modelo, grupo=grupo, fase=fase, dia=paso + 1, MAE=q.e_modelo.mean(),
                                 MAE_persistencia=q.e_pers.mean(), mejora_pct=100 * (1 - q.e_modelo.mean() / q.e_pers.mean()),
                                 p_DM=dm_test(q.e_modelo - q.e_pers, max(paso, 1))))
    pd.DataFrame(resumen).to_csv(SALIDA / f'horizonte{H}_historial{L}_resumen.csv', index=False)
    pd.DataFrame(por_paso).to_csv(SALIDA / f'horizonte{H}_historial{L}_por_dia.csv', index=False)
    print(pd.DataFrame(resumen).round(4).to_string(index=False))


def inicio_entrenamiento(inicios=('2015-01-02', '2018-01-01', '2020-01-01', '2022-01-01'), grupos=('A', 'B', 'C', 'Cp')):
    """XGBoost dedicado entrenado desde distintos años de inicio; la evaluación no cambia."""
    import modelo_xgboost_dedicado as xd
    warnings.filterwarnings('ignore')
    filas = []
    for ini in inicios:
        dm.CFG['inicio'] = ini
        px, _ = xd.correr(list(grupos))
        px = px.dropna(subset=['real'])
        px['fase'] = np.where(px.periodo.eq('retrospectiva'), 'retrospectiva', 'validacion')
        px['e'] = (px.real - px.prediccion).abs()
        for (grupo, fase), g in px.groupby(['grupo', 'fase']):
            filas.append(dict(inicio=ini, grupo=grupo, fase=fase, MAE=g.e.mean(), n=len(g)))
    t = pd.DataFrame(filas)
    t.to_csv(SALIDA / 'inicio_entrenamiento_xgboost.csv', index=False)
    print(t.pivot_table(index=['fase', 'grupo'], columns='inicio', values='MAE').round(4).to_string())


def bootstrap_bloques(d, bloque=14, B=2000, semilla=0):
    """IC 95 % de la media de d con bootstrap de bloques móviles (conserva la autocorrelación por ventanas solapadas)."""
    d = np.asarray(d)
    n = len(d)
    rng = np.random.default_rng(semilla)
    nb = int(np.ceil(n / bloque))
    inicios = rng.integers(0, n - bloque + 1, size=(B, nb))
    idx = (inicios[:, :, None] + np.arange(bloque)).reshape(B, -1)[:, :n]
    medias = d[idx].mean(1)
    return np.percentile(medias, [2.5, 97.5])


def escenarios():
    """H1 y H2 y comparación con la persistencia: diferencia de MAE por origen, IC 95 %, Diebold-Mariano y tamaño del efecto.
    La pérdida de cada origen es el error absoluto medio de sus siete días; las 3 semillas se promedian antes de medir el error."""
    import metricas as me
    p = me.cargar().dropna(subset=['real'])
    e = p.groupby(['modelo', 'grupo', 'periodo', 'origen', 'paso', 'real'], as_index=False).prediccion.mean()
    e['err'] = (e.real - e.prediccion).abs()
    L = e.groupby(['modelo', 'grupo', 'periodo', 'origen'], as_index=False).err.mean()
    L['fase'] = np.where(L.periodo.eq('retrospectiva'), 'retrospectiva', 'validacion')
    perdida = {(m, g): d.set_index(['periodo', 'origen']).err for (m, g), d in L.groupby(['modelo', 'grupo'])}
    fase_de = L.drop_duplicates('periodo').set_index('periodo').fase.to_dict()
    pares = []
    for m in ['ARIMAX', 'XGBoost', 'XGBoost dedicado', 'NBEATSx']:
        pares += [(f'{b} frente a {a}', m, b, m, a) for a, b in [('A', 'B'), ('B', 'C'), ('B', 'Cp'), ('B', 'Ct')]]
        pares += [(f'{g} frente a la persistencia', m, g, 'Persistencia', 'ref') for g in ['A', 'B', 'C', 'Cp', 'Ct']]
    filas = []
    for etiqueta, m1, g1, m0, g0 in pares:
        if (m1, g1) not in perdida or (m0, g0) not in perdida:
            continue
        j = pd.concat([perdida[(m1, g1)].rename('l1'), perdida[(m0, g0)].rename('l0')], axis=1).dropna().reset_index()
        j['fase'] = j.periodo.map(fase_de)
        for fase, q in j.groupby('fase'):
            q = q.sort_values(['origen'])
            d = (q.l1 - q.l0).to_numpy()
            lo, hi = bootstrap_bloques(d)
            filas.append(dict(modelo=m1, comparacion=etiqueta, fase=fase, n_origenes=len(q), MAE_referencia=q.l0.mean(),
                              dif_MAE=d.mean(), IC95_inf=lo, IC95_sup=hi, dif_pct=100 * d.mean() / q.l0.mean(),
                              d_efecto=d.mean() / d.std(ddof=1), p_DM=dm_test(d, 12)))
    t = pd.DataFrame(filas)
    t.to_csv(SALIDA / 'escenarios_diebold_mariano.csv', index=False)
    print(t.round(4).to_string(index=False))


def efecto_imputacion():
    """XGBoost compartido y NBEATSx con cuatro imputaciones: KNN original, último valor, Kalman sin fuga y Kalman con fuga."""
    import metricas as me
    import modelo_nbeatsx as nb
    import modelo_xgboost as mx
    warnings.filterwarnings('ignore')
    variantes = {'KNN (k=10), sin limpiar': ('knn', False), 'Último valor observado + limpieza': ('ultimo', True),
                 'Kalman, suavizado hasta el corte + filtro, con limpieza': ('kalman_train', True),
                 'Kalman, suavizado total (artículo semilla, con fuga), con limpieza': ('kalman_total', True)}
    filas = []
    for nombre, (modo, limpiar) in variantes.items():
        dm.CFG['imputacion'], dm.CFG['limpiar_atipicos'] = modo, limpiar
        dm.diario_imputado.cache_clear()
        px, _ = mx.correr()
        pn, _ = nb.correr(guardar_modelos=False)
        t = me.comparar(pd.concat([px, pn[pn.modelo == 'NBEATSx']])).reset_index()
        filas.append(t.assign(imputacion=nombre))
    t = pd.concat(filas).rename(columns={'validación': 'MAE_validacion', 'retrospectiva': 'MAE_retrospectiva'})
    t.to_csv(SALIDA / 'imputacion_efecto_en_modelos.csv', index=False)
    print(t.round(4).to_string(index=False))


if __name__ == '__main__':
    SALIDA.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == 'imputacion':
        imputacion()
    elif sys.argv[1] == 'inicio':
        inicio_entrenamiento()
    elif sys.argv[1] == 'escenarios':
        escenarios()
    elif sys.argv[1] == 'efecto_imputacion':
        efecto_imputacion()
    else:
        horizontes(int(sys.argv[2]), int(sys.argv[3]))
