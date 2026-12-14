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


def limpiar_atipicos(d, corte, k_razon=4., k_propio=.35, ventana=5):
    """Pasa a faltante un precio regional si a la vez (a) su razón con Lima se aleja más de k_razon desviaciones
    robustas (MAD) de la mediana de entrenamiento y (b) difiere más de k_propio de la mediana de las últimas
    `ventana` observaciones aceptadas de la misma región. Solo usa información anterior. Los datos originales no se alteran."""
    out, marcados = d.copy(), []
    lima = d.precio_lima
    for r in REGIONES:
        c = f'precio_{r}'
        q = (d[c] / lima).where(d.fecha <= pd.Timestamp(corte))
        med = q.median()
        mad = (q - med).abs().median() * 1.4826
        z = ((d[c] / lima) - med).abs() / mad
        aceptados = []
        for i in np.flatnonzero(d[c].notna().to_numpy()):
            v = d[c].iat[i]
            ref = np.median(aceptados[-ventana:]) if len(aceptados) >= 3 else np.nan
            if np.isfinite(z.iat[i]) and z.iat[i] > k_razon and np.isfinite(ref) and abs(v - ref) / ref > k_propio:
                out.iat[i, out.columns.get_loc(c)] = np.nan
                marcados.append((r, d.fecha.iat[i], v))
            else:
                aceptados.append(v)
    out.attrs['atipicos'] = marcados
    return out


def imputar_ultimo(d):
    """Rellena precios regionales con el último valor observado (causal) y cuenta los días desde esa observación."""
    out = d.copy()
    for region in REGIONES:
        c = f'precio_{region}'
        obs = out[c].notna()
        out[f'obs_{region}'] = obs.astype('int8')
        out[c] = out[c].ffill()
        out[f'imp_{region}'] = (~obs & out[c].notna()).astype('int8')
        grupo = obs.cumsum()
        out[f'dias_{region}'] = out.groupby(grupo).cumcount().where(grupo > 0, np.nan).astype(float)
    out['obs_lima'] = out.precio_lima.notna().astype('int8')
    return out


def imputar_kalman(d, corte, modo):
    """Nivel local (Kalman) por región. 'total': suavizado sobre toda la serie, como el artículo semilla (usa datos
    futuros, con fuga de información). 'train': suavizado hasta el corte y filtro causal después."""
    from statsmodels.tsa.statespace.structural import UnobservedComponents as UC
    out = d.copy()
    n = int((d.fecha <= pd.Timestamp(corte)).sum())
    for region in REGIONES:
        c = f'precio_{region}'
        y = d[c].to_numpy(float)
        params = UC(y[:n], level='local level').fit(disp=False).params
        completo = UC(y, level='local level').smooth(params)
        if modo == 'total':
            nivel = completo.smoothed_state[0]
        else:
            nivel = np.concatenate([UC(y[:n], level='local level').smooth(params).smoothed_state[0], completo.filtered_state[0][n:]])
        obs = np.isfinite(y)
        out[f'obs_{region}'] = obs.astype('int8')
        out[c] = np.where(obs, y, nivel)
        out[f'imp_{region}'] = (~obs).astype('int8')
        grupo = np.cumsum(obs)
        out[f'dias_{region}'] = pd.Series(grupo).groupby(grupo).cumcount().where(grupo > 0, np.nan).astype(float).to_numpy()
    out['obs_lima'] = out.precio_lima.notna().astype('int8')
    return out


def diario_limpio(corte):
    return limpiar_atipicos(diario_base(), corte) if CFG.get('limpiar_atipicos') else diario_base()


@lru_cache(None)
def diario_imputado(corte):
    base = diario_limpio(corte)
    if CFG.get('imputacion', 'knn') == 'ultimo':
        return imputar_ultimo(base)
    if CFG.get('imputacion') in ('kalman_total', 'kalman_train'):
        return imputar_kalman(base, corte, CFG['imputacion'].split('_')[1])
    return imputar_knn(base, CFG['k_knn'], corte)


def periodos():
    """Tres validaciones temporales y el tramo final, con su corte de ajuste."""
    lista = [dict(nombre=f['nombre'], corte=f['corte'], fin=f['fin']) for f in CFG['folds']]
    return lista + [dict(CFG['final'])]


def indices_origen(fechas, desde, hasta, origen_max=None):
    """Origenes D con D>=desde y último objetivo D+H-1<=hasta, con contexto mínimo (y D<=origen_max si se da)."""
    f = pd.DatetimeIndex(fechas)
    i = np.arange(CFG['contexto_minimo'], len(f) - H + 1)
    ok = (f[i] >= pd.Timestamp(desde)) & (f[i + H - 1] <= pd.Timestamp(hasta))
    if origen_max is not None:
        ok &= f[i] <= pd.Timestamp(origen_max)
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
        extra=variables_extra(d, idx),
        fecha_emision=d.fecha.to_numpy()[idx], fechas_objetivo=d.fecha.to_numpy()[futuro],
        y=y, mascara_y=np.isfinite(y), ultimo_lima=ultimo,
        lima_hist=lima[pasado], reg_hist=reg('precio')[pasado], obs_reg_hist=reg('obs')[pasado],
        imp_reg_hist=reg('imp')[pasado], dias_reg_hist=(reg('dias')[pasado] if 'dias_ayacucho' in d else None), cal_hist=cal[pasado], cal_fut=cal[futuro],
        clima_hist=clima().to_numpy(float)[pasado], clima_cols=list(clima().columns))


def variables_extra(d, idx):
    """Variables causales en D-1: medias/desviaciones móviles, spreads, lluvia acumulada y anomalía térmica."""
    lima = d.precio_lima.ffill()
    ult = lima.shift(1)
    out = {'lima': {}, 'reg': {}, 'clima_p': {}, 'clima_t': {}}
    for w in (3, 7, 14, 28):
        out['lima'][f'lima_m{w}'] = (lima.rolling(w, min_periods=1).mean().shift(1) - ult)
    for w in (7, 14):
        out['lima'][f'lima_sd{w}'] = lima.rolling(w, min_periods=2).std().shift(1)
    for r in REGIONES:
        x = d[f'precio_{r}'].ffill()
        out['reg'][f'spread_{r}'] = ult - x.shift(1)
        for w in (7, 28):
            out['reg'][f'{r}_m{w}'] = x.rolling(w, min_periods=1).mean().shift(1) - x.shift(1)
    c = clima()
    for col in c.columns:
        s = c[col].reset_index(drop=True)
        s.index = d.index
        if col.startswith('precip'):
            for w in (7, 14, 30):
                out['clima_p'][f'{col}_ac{w}'] = s.rolling(w, min_periods=1).sum().shift(1)
        elif col.startswith('tmed'):
            out['clima_t'][f'{col}_anom'] = s.rolling(7, min_periods=1).mean().shift(1) - s.rolling(60, min_periods=1).mean().shift(1)
    out['reg_sem'], out['clima_lp'] = {}, {}
    for r in REGIONES:
        x = d[f'precio_{r}']  # observado, sin imputar
        for k in range(4):
            s = 1 + 7 * k
            out['reg_sem'][f'{r}_sem{k + 1}'] = x.rolling(7, min_periods=1).mean().shift(s)
            out['reg_sem'][f'{r}_n{k + 1}'] = x.notna().astype(float).rolling(7).sum().shift(s)
        out['reg_sem'][f'{r}_dif_lima'] = out['reg_sem'][f'{r}_sem1'] - lima.rolling(7, min_periods=1).mean().shift(1)
    for r in REGIONES:
        P = c[f'precip_{r}'].reset_index(drop=True).set_axis(d.index)
        Tm = c[f'tmed_{r}'].reset_index(drop=True).set_axis(d.index)
        Tn = c[f'tmin_{r}'].reset_index(drop=True).set_axis(d.index)
        for w in (30, 90, 180):
            acum = P.rolling(w, min_periods=w // 2).sum()
            out['clima_lp'][f'{r}_p{w}_anom'] = (acum - P.rolling(365, min_periods=180).mean() * w).shift(1)
            out['clima_lp'][f'{r}_t{w}_anom'] = (Tm.rolling(w, min_periods=w // 2).mean() - Tm.rolling(365, min_periods=180).mean()).shift(1)
        for w in (30, 90):
            out['clima_lp'][f'{r}_helada{w}'] = (Tn <= 2).astype(float).rolling(w, min_periods=w // 2).sum().shift(1)
        out['clima_lp'][f'{r}_secos30'] = (P < 1).astype(float).rolling(30, min_periods=15).sum().shift(1)
    return {k: {n: v.to_numpy(float)[idx] for n, v in g.items()} for k, g in out.items()}


def bloques(periodo):
    """Reajuste periódico: divide un periodo en tramos de `reajustar_cada` días. En cada tramo el modelo se reentrena con
    todo lo observado hasta su corte y pronostica los orígenes del tramo (como se haría en operación)."""
    paso = CFG.get('reajustar_cada')
    fin = pd.Timestamp(periodo['fin'])
    corte = pd.Timestamp(periodo['corte'])
    if not paso:
        return [dict(periodo)]
    lista = []
    while corte < fin:
        tope = min(corte + pd.Timedelta(days=paso), fin)
        lista.append(dict(nombre=periodo['nombre'], corte=str(corte.date()), fin=periodo['fin'], origen_max=str(tope.date())))
        corte = tope
    return lista


def recortar(v, mascara, n=None):
    """Subconjunto de ventanas (filas con mascara verdadera); deja intactas las listas y los None."""
    n = len(v['y']) if n is None else n
    return {k: recortar(x, mascara, n) if isinstance(x, dict) else
            (x[mascara] if isinstance(x, np.ndarray) and len(x) == n else x) for k, x in v.items()}


def internas(tr, k=None):
    """`k` particiones internas consecutivas hacia atrás (ajuste, validación) para elegir árboles o pasos sin mirar la
    evaluación. Cada validación dura `validacion_interna` días; el ajuste termina H días antes para que los
    objetivos no se solapen. Elegir con la mediana de varias ventanas es más estable que con una sola."""
    k = k or CFG.get('particiones_internas', 1)
    f = pd.DatetimeIndex(tr['fecha_emision'])
    dias = pd.Timedelta(days=CFG['validacion_interna'])
    salida = []
    for j in range(k):
        fin = f.max() - j * dias
        inicio = fin - dias + pd.Timedelta(days=1)
        ajuste, valid = f <= inicio - pd.Timedelta(days=H), (f >= inicio) & (f <= fin)
        if ajuste.sum() >= 365 and valid.any():
            salida.append((recortar(tr, ajuste), recortar(tr, valid)))
    return salida


def interna(tr):
    return internas(tr, 1)[0]


def conjunto(periodo):
    """Ventanas de entrenamiento y de evaluación de un periodo, sin mirar más allá del corte."""
    corte = periodo['corte']
    d = diario_imputado(corte)
    tr = ventanas(d, indices_origen(d.fecha, CFG['inicio'], corte))
    ev = ventanas(d, indices_origen(d.fecha, pd.Timestamp(corte) + pd.Timedelta(days=1), periodo['fin'], periodo.get('origen_max')))
    stats = clima().loc[:pd.Timestamp(corte)].agg(['mean', 'std'])
    return tr, ev, stats


def seleccion_clima(v, grupo, stats):
    """Canales de clima estandarizados con media y desviación hasta el corte."""
    cols = columnas_clima(grupo)
    if not cols:
        return np.zeros(v['clima_hist'].shape[:2] + (0,), np.float32)
    i = [v['clima_cols'].index(c) for c in cols]
    return ((v['clima_hist'][:, :, i] - stats.loc['mean', cols].to_numpy()) / stats.loc['std', cols].to_numpy()).astype(np.float32)
