"""Métricas por paso del horizonte y utilidades de predicción de referencia."""
import numpy as np
import pandas as pd

COLS = ['modelo', 'grupo', 'periodo', 'semilla', 'origen', 'paso', 'fecha_objetivo', 'real', 'prediccion']


def tabla(v, pred, modelo, grupo, periodo, semilla=-1):
    n, h = pred.shape
    assert pred.shape == v['y'].shape and np.isfinite(pred).all()
    return pd.DataFrame(dict(
        modelo=modelo, grupo=grupo, periodo=periodo, semilla=semilla,
        origen=np.repeat(v['fecha_emision'], h), paso=np.tile(np.arange(h), n),
        fecha_objetivo=v['fechas_objetivo'].reshape(-1), real=v['y'].reshape(-1), prediccion=pred.reshape(-1)))


def persistencia(v):
    return np.repeat(v['ultimo_lima'][:, None], v['y'].shape[1], axis=1)


def denominador(d, corte, rezago=7):
    y = d.loc[d.fecha <= pd.Timestamp(corte), 'precio_lima'].to_numpy(float)
    ok = np.isfinite(y[rezago:]) & np.isfinite(y[:-rezago])
    return float(np.abs(y[rezago:] - y[:-rezago])[ok].mean())


def _m(real, pred, escala):
    ok = np.isfinite(real)
    e = real[ok] - pred[ok]
    s = np.abs(real[ok]) + np.abs(pred[ok])
    mae = float(np.abs(e).mean())
    return dict(MAE=mae, RMSE=float(np.sqrt((e ** 2).mean())),
                sMAPE=float(200 * np.divide(np.abs(e), s, out=np.zeros_like(s), where=s > 0).mean()),
                MASE=mae / escala, pares=int(ok.sum()))


def resumen(pred, escalas):
    """MAE, RMSE, sMAPE y MASE por modelo/grupo/periodo/semilla; paso -1 = todos los pasos."""
    filas = []
    for k, g in pred.groupby(['modelo', 'grupo', 'periodo', 'semilla']):
        e = escalas[k[2]]
        filas.append(dict(zip(['modelo', 'grupo', 'periodo', 'semilla'], k), paso=-1, **_m(g.real.to_numpy(), g.prediccion.to_numpy(), e)))
        for p, gp in g.groupby('paso'):
            filas.append(dict(zip(['modelo', 'grupo', 'periodo', 'semilla'], k), paso=p, **_m(gp.real.to_numpy(), gp.prediccion.to_numpy(), e)))
    return pd.DataFrame(filas)


def escalas():
    import datos_modelado as dm
    return {p['nombre']: denominador(dm.diario_base(), p['corte']) for p in dm.periodos()}


def guardar(pred, ajustes, nombre):
    import datos_modelado as dm
    (dm.ROOT / 'data/processed/predicciones').mkdir(parents=True, exist_ok=True)
    (dm.ROOT / 'reports/resultados').mkdir(parents=True, exist_ok=True)
    pred.to_csv(dm.ROOT / f'data/processed/predicciones/{nombre}.csv', index=False)
    ajustes.to_csv(dm.ROOT / f'reports/resultados/ajustes_{nombre}.csv', index=False)


def cargar():
    import datos_modelado as dm
    partes = [pd.read_csv(p, parse_dates=['origen', 'fecha_objetivo']) for p in sorted((dm.ROOT / 'data/processed/predicciones').glob('*.csv'))]
    return pd.concat(partes, ignore_index=True)


def comparar(pred):
    """MAE medio de validación (3 folds x semillas) y de la retrospectiva, por modelo y grupo."""
    r = resumen(pred, escalas())
    r['fase'] = np.where(r.periodo.eq('retrospectiva'), 'retrospectiva', 'validación')
    r = r[r.paso.eq(-1)]
    r = r.groupby(['modelo', 'grupo', 'fase', 'periodo']).MAE.mean().groupby(['modelo', 'grupo', 'fase']).mean()
    return r.unstack('fase').round(4)


def tabla_articulo(pred):
    """Columnas del artículo semilla: RMSE, MAE, sMAPE, MASE y QL (pinball 0,5 = MAE/2), por fase."""
    r = resumen(pred, escalas())
    r = r[r.paso.eq(-1)].assign(fase=lambda d: np.where(d.periodo.eq('retrospectiva'), 'Retrospectiva', 'Validación'))
    t = r.groupby(['fase', 'modelo', 'grupo', 'periodo'])[['RMSE', 'MAE', 'sMAPE', 'MASE']].mean()
    t = t.groupby(['fase', 'modelo', 'grupo']).mean()
    t['QL'] = t.MAE / 2
    orden = {'Persistencia': 0, 'ARIMAX': 1, 'XGBoost': 2, 'XGBoost dedicado': 3, 'NBEATSx': 4}
    return t.reset_index().sort_values(['fase', 'modelo', 'grupo'], key=lambda s: s.map(orden) if s.name == 'modelo' else s,
                                        ascending=[False, True, True])
