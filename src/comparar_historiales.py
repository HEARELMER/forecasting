"""Comparar longitud de historial con Lima/calendario sin consultar test."""
from pathlib import Path
import argparse
import hashlib
import importlib.metadata
import json
import time
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from preprocesamiento_knn import ROOT, tabla_md
from modelar_xgboost import BASE, LAGS, VENTANAS, metricas, persistencia, escala_mase
from experimentar_xgboost_7d import FOLDS, huellas_previas

HISTORIALES = (7, 14, 30, 60, 180)
PROFUNDIDAD = 3
CLAVES_FILAS = ('X_hist', 'X_futuro', 'y', 'mascara_y', 'fecha_emision', 'fechas_objetivo')


def cargar_train(root=ROOT):
    ruta = root / 'data/processed/xgboost_7d/ventanas_train.npz'
    with np.load(ruta, allow_pickle=False) as archivo:
        datos = {k: archivo[k] for k in (*CLAVES_FILAS, 'nombres_hist', 'nombres_futuro')}
    if datos['fechas_objetivo'].max() > np.datetime64('2024-06-18'):
        raise ValueError('La comparación solo puede recibir objetivos del train original')
    return datos


def seleccionar_filas(datos, mascara):
    return {k: v[mascara] if k in CLAVES_FILAS else v for k, v in datos.items()}


def dividir_fold(datos, corte, inicio_val, fin_val):
    fechas = datos['fechas_objetivo']
    train = seleccionar_filas(datos, fechas[:, -1] <= np.datetime64(corte))
    val = seleccionar_filas(datos, (fechas[:, 0] >= np.datetime64(inicio_val))
                           & (fechas[:, -1] <= np.datetime64(fin_val)))
    assert len(train['y']) and len(val['y'])
    assert train['fechas_objetivo'].max() < val['fechas_objetivo'].min()
    return train, val


def entradas(datos, historial):
    if historial not in HISTORIALES:
        raise ValueError('Historial fuera de los candidatos definidos')
    nombres_hist = list(datos['nombres_hist'])
    serie = datos['X_hist'][:, -historial:, nombres_hist.index('precio_lima')]
    observado = datos['X_hist'][:, -historial:, nombres_hist.index('observado_precio_lima')]
    columnas, nombres = [], []
    for lag in LAGS:
        if lag <= historial:
            columnas.append(serie[:, -lag])
            nombres.append(f'precio_lima_lag_{lag}')
    ventanas = [w for w in VENTANAS if w <= historial]
    if historial not in ventanas:
        ventanas.append(historial)
    for w in ventanas:
        parte = serie[:, -w:]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            media, std = np.nanmean(parte, axis=1), np.nanstd(parte, axis=1)
        for nombre, valores in [('media', media), ('std', std),
                               ('fraccion_disponible', np.isfinite(parte).mean(axis=1)),
                               ('fraccion_observada', observado[:, -w:].mean(axis=1))]:
            columnas.append(valores)
            nombres.append(f'precio_lima_{nombre}_{w}')
    for calendario in datos['nombres_futuro']:
        columnas.append(datos['X_hist'][:, -1, nombres_hist.index(calendario)])
        nombres.append(f'{calendario}_ultimo_historial')
    x_hist = np.column_stack(columnas).astype(np.float32)
    n, h = datos['y'].shape
    assert h == 7
    x = np.concatenate([np.repeat(x_hist, h, axis=0),
        np.tile(np.arange(1, h+1, dtype=np.float32), n)[:, None],
        datos['X_futuro'].reshape(n*h, -1)], axis=1)
    nombres += ['horizonte_dias'] + [f'{c}_objetivo' for c in datos['nombres_futuro']]
    mascara = datos['mascara_y'].ravel()
    assert np.array_equal(mascara, np.isfinite(datos['y']).ravel())
    assert x.shape[1] == len(nombres)
    return x, datos['y'].ravel(), mascara, nombres


def elegir(resultados):
    resumen = resultados.groupby('historial_dias', as_index=False).agg(
        MAE_cv=('MAE', 'mean'), RMSE_cv=('RMSE', 'mean'), MASE_cv=('MASE', 'mean'),
        MAE_std=('MAE', 'std'), folds=('fold', 'nunique'),
        arboles_mediana=('arboles_elegidos', 'median'), caracteristicas=('caracteristicas', 'first'))
    if set(resumen.historial_dias) != set(HISTORIALES) or not resumen.folds.eq(len(FOLDS)).all():
        raise ValueError('Comparación incompleta: cinco historiales y tres folds requeridos')
    mejor = resumen.sort_values(['MAE_cv', 'historial_dias']).iloc[0]
    return resumen, dict(historial_dias=int(mejor.historial_dias),
                         n_estimators=max(1, int(mejor.arboles_mediana)), max_depth=PROFUNDIDAD)


def huellas_evidencia(root):
    previas = huellas_previas(root)
    for carpeta in ['data/processed/xgboost_7d', 'models/xgboost_7d', 'reports/xgboost_7d']:
        for p in sorted((root / carpeta).rglob('*')):
            if p.is_file():
                previas[str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()
    p = root / 'notebooks/04_xgboost_7dias.ipynb'
    previas[str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return previas


def ejecutar(root=ROOT):
    antes = huellas_evidencia(root)
    rutas = {n: root / p / 'historiales_7d' for n, p in
             [('reportes', 'reports'), ('modelos', 'models'), ('datos', 'data/processed')]}
    for ruta in rutas.values():
        ruta.mkdir(parents=True, exist_ok=True)
    datos = cargar_train(root)
    diario = pd.read_csv(root / 'data/interim/cobertura_calendario_diario.csv', parse_dates=['fecha'])
    diario = diario.loc[diario.fecha <= '2024-06-18']
    resultados, referencias, por_horizonte = [], [], []
    for fold, (corte, inicio, fin) in enumerate(FOLDS, start=1):
        train, val = dividir_fold(datos, corte, inicio, fin)
        escala = escala_mase(diario, corte)
        referencia = metricas(val['y'], persistencia(val), val['mascara_y'], escala,
                              'persistencia', 'validacion')
        referencia['fold'] = fold
        referencias.append(referencia)
        np.savez_compressed(rutas['datos'] / f'validacion_fold{fold}.npz',
            y=val['y'], mascara_y=val['mascara_y'], fechas_objetivo=val['fechas_objetivo'],
            fecha_emision=val['fecha_emision'], persistencia=persistencia(val))
        for historial in HISTORIALES:
            xt, yt, mt, nombres = entradas(train, historial)
            xv, yv, mv, nombres_val = entradas(val, historial)
            assert nombres == nombres_val
            modelo = XGBRegressor(**BASE, max_depth=PROFUNDIDAD, n_estimators=800,
                                  early_stopping_rounds=40)
            inicio_t = time.perf_counter()
            modelo.fit(xt[mt], yt[mt], eval_set=[(xv[mv], yv[mv])], verbose=False)
            segundos = time.perf_counter() - inicio_t
            pred = modelo.predict(xv).reshape(val['y'].shape)
            medidas = metricas(val['y'], pred, val['mascara_y'], escala,
                               f'XGBoost_historial_{historial}', 'validacion')
            medidas['fold'], medidas['historial_dias'] = fold, historial
            por_horizonte.append(medidas)
            fila = medidas.iloc[0].to_dict()
            fila.update(arboles_elegidos=int(modelo.best_iteration+1), segundos=segundos,
                caracteristicas=len(nombres), filas_train=int(mt.sum()), filas_validacion=int(mv.sum()))
            resultados.append(fila)
            etiqueta = f'fold{fold}_historial{historial}'
            modelo.save_model(rutas['modelos'] / f'{etiqueta}.ubj')
            np.save(rutas['datos'] / f'pred_{etiqueta}.npy', pred, allow_pickle=False)
            pd.DataFrame(modelo.evals_result()['validation_0']).to_csv(
                rutas['reportes'] / f'curva_{etiqueta}.csv', index_label='iteracion')
            print(f'Fold {fold}, historial {historial}: MAE={fila["MAE"]:.4f}', flush=True)
    resultados = pd.DataFrame(resultados)
    referencias = pd.concat(referencias, ignore_index=True)
    por_horizonte = pd.concat(por_horizonte, ignore_index=True)
    resumen, elegido = elegir(resultados)
    mae_referencia = float(referencias.loc[referencias.horizonte.eq('todos'), 'MAE'].mean())
    resumen['mejora_frente_persistencia_pct'] = 100 * (1 - resumen.MAE_cv / mae_referencia)
    for tabla, nombre in [(resultados, 'resultados_folds'), (referencias, 'persistencia_cv'),
                          (por_horizonte, 'metricas_por_horizonte'), (resumen, 'resumen_cv')]:
        tabla.to_csv(rutas['reportes'] / f'{nombre}.csv', index=False)
    config = dict(horizonte_dias=7, historiales=list(HISTORIALES), grupo='Lima + calendario',
        seleccion=elegido, folds=[dict(corte=c, inicio_validacion=i, fin_validacion=f) for c, i, f in FOLDS],
        criterio='MAE medio de tres folds, igual peso; desempate por historial menor',
        arboles_finales='mediana entera inferior de cantidades elegidas por parada temprana',
        emision='cierre D; historial termina D-1; objetivos D+1 a D+7',
        parametros_base=BASE, max_arboles=800, parada_temprana=40,
        comparabilidad='mismos orígenes/objetivos/máscaras; inicio común después de 180 días',
        nuevas_filas_por_historial_corto=False, test_evaluado_en_este_experimento=False,
        estado='selección exploratoria; test previamente examinado en experimentos anteriores',
        versiones={n: importlib.metadata.version(n) for n in ['xgboost', 'numpy', 'pandas']},
        huellas_evidencia=antes,
        sha256_implementacion=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (rutas['reportes'] / 'configuracion.json').write_text(json.dumps(config, indent=2, ensure_ascii=False) + '\n')
    # Refit con todo train y árboles fijados en CV; no se generan predicciones de test.
    x, y, mascara, nombres = entradas(datos, elegido['historial_dias'])
    final = XGBRegressor(**BASE, max_depth=PROFUNDIDAD, n_estimators=elegido['n_estimators'])
    inicio = time.perf_counter()
    final.fit(x[mascara], y[mascara], verbose=False)
    tiempo = time.perf_counter() - inicio
    final.save_model(rutas['modelos'] / 'final_A.ubj')
    recargado = XGBRegressor()
    recargado.load_model(rutas['modelos'] / 'final_A.ubj')
    np.testing.assert_array_equal(final.predict(x[:100]), recargado.predict(x[:100]))
    (rutas['modelos'] / 'columnas.json').write_text(json.dumps(nombres, indent=2) + '\n')
    pd.DataFrame([dict(segundos=tiempo, filas_train=int(mascara.sum()),
                       caracteristicas=len(nombres), **elegido)]).to_csv(rutas['reportes'] / 'refit.csv', index=False)
    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    ax.bar(resumen.historial_dias.astype(str), resumen.MAE_cv, label='XGBoost')
    ax.axhline(mae_referencia, color='black', linestyle='--', label='Último precio conocido')
    ax.set(xlabel='Historial disponible (días)', ylabel='MAE medio de validación (S/kg)',
           title='Pronóstico de siete días: comparación de historiales')
    ax.legend(fontsize=8)
    fig.savefig(rutas['reportes'] / 'comparacion.png', dpi=150)
    plt.close(fig)
    informe = f'''# Comparación de historiales: XGBoost Lima y calendario

## Qué se comparó

Historiales de 7, 14, 30, 60 y 180 días para pronosticar siete precios diarios D+1…D+7,
con precios hasta D−1. Solo Lima/calendario, sin regiones ni imputación del objetivo.
La publicación hasta D−1 sigue siendo un supuesto pendiente de verificación.
Tres validaciones expansivas dentro de train, sin volver a evaluar test.
Se mantienen iguales orígenes, etiquetas y máscaras para todos los candidatos: no se añaden
ejemplos anteriores solo porque un historial más corto permita construirlos.

Se restringen los rezagos al historial elegido y los resúmenes a ventanas que no lo superen;
se añade un resumen del historial completo. Con 180 días se reproduce exactamente la
representación y configuración A anterior. La profundidad se mantiene en 3 para aislar
el efecto del historial. Hasta 800 árboles y parada temprana con paciencia 40, MAE de validación.

## Resultados de validación

{tabla_md(resumen)}

Persistencia: MAE medio **{mae_referencia:.6f} S/kg**. Mejora porcentual positiva indica
menor error que persistencia; negativa indica mayor error. Se promedian los tres folds
con igual peso. MAE_std describe dispersión entre periodos, no un intervalo de confianza.
MAE/RMSE en S/kg; MASE con denominador estacional de siete días del entrenamiento de cada fold.

Configuración seleccionada: **{json.dumps(elegido)}**. La elección usa únicamente validación;
su error es de selección y no una estimación nueva e independiente.

![Comparación de historiales](comparacion.png)

## Artefactos y límites

Se guardan predicciones/curvas/modelos por fold y métricas por horizonte. El modelo elegido
se reajusta con todo train, con mediana de árboles elegidos en CV, y se conserva con sus columnas.
**No se calcularon nuevas métricas ni predicciones de test.** Ese periodo ya había sido
examinado y esta búsqueda es exploratoria. No garantiza que el historial elegido mejore
fuera de estos periodos. Los errores agregan pares origen–horizonte superpuestos.

Los ejemplos de entrenamiento siguen cubriendo años: historial es la información disponible
en cada ejemplo, no el número total de días usados para entrenar. Los NaN del historial
permanecen para el manejo nativo de XGBoost y las etiquetas ausentes se excluyen.
Los originales y resultados previos se verifican por SHA-256 y se conservan intactos.
'''
    (rutas['reportes'] / 'informe.md').write_text(informe)
    assert antes == huellas_evidencia(root)
    print(resumen.to_string(index=False), flush=True)
    return dict(resumen=resumen, seleccion=elegido, persistencia_mae=mae_referencia)


if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    ejecutar()
