"""XGBoost directo con horizonte como entrada, selección temporal y test reservado."""
from pathlib import Path
import argparse
import hashlib
import importlib.metadata
import json
import platform
import time
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from preprocesamiento_knn import ROOT, PRECIOS, SEMILLA, tabla_md

LAGS = (1, 2, 3, 7, 14, 30, 60, 90, 180)
VENTANAS = (7, 30, 90, 180)
BASE = dict(objective='reg:squarederror', eval_metric='mae', tree_method='hist',
            device='cpu', learning_rate=.05, subsample=.8, colsample_bytree=.8,
            max_bin=128, n_jobs=6, random_state=SEMILLA, reg_lambda=1.)
CANDIDATOS = (3, 5)


def cargar_ventanas(nombre, root=ROOT):
    ruta = root / f'data/processed/knn_90d/ventanas_{nombre}.npz'
    with np.load(ruta, allow_pickle=False) as datos:
        # La tabla de 3600 columnas se reemplaza por rezagos y resúmenes explícitos.
        return {n: datos[n] for n in ['X_hist', 'X_futuro', 'y', 'mascara_y',
                'fecha_emision', 'fechas_objetivo', 'nombres_hist', 'nombres_futuro']}


def caracteristicas(datos, grupo):
    if grupo not in ('A', 'B'):
        raise ValueError('Grupo debe ser A o B')
    x = datos['X_hist']
    assert x.shape[1] == 180
    nombres = list(datos['nombres_hist'])
    columnas, etiquetas = [], []
    seleccion = PRECIOS[:1] if grupo == 'A' else PRECIOS
    for precio in seleccion:
        serie = x[:, :, nombres.index(precio)]
        for lag in LAGS:
            columnas.append(serie[:, -lag])
            etiquetas.append(f'{precio}_lag_{lag}')
        for w in VENTANAS:
            parte = serie[:, -w:]
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                media = np.nanmean(parte, axis=1)
                desv = np.nanstd(parte, axis=1)
            for sufijo, valores in [('media', media), ('std', desv),
                                    ('fraccion_disponible', np.isfinite(parte).mean(axis=1))]:
                columnas.append(valores)
                etiquetas.append(f'{precio}_{sufijo}_{w}')
            observado = x[:, -w:, nombres.index(f'observado_{precio}')].mean(axis=1)
            columnas.append(observado)
            etiquetas.append(f'{precio}_fraccion_observada_{w}')
            if precio != 'precio_lima':
                region = precio.removeprefix('precio_')
                columnas.append(x[:, -w:, nombres.index(f'imputado_{region}')].mean(axis=1))
                etiquetas.append(f'{precio}_fraccion_imputada_{w}')
    for calendario in datos['nombres_futuro']:
        columnas.append(x[:, -1, nombres.index(calendario)])
        etiquetas.append(f'{calendario}_ultimo_historial')
    return np.column_stack(columnas).astype(np.float32), etiquetas


def expandir_horizontes(datos, grupo):
    historial, nombres = caracteristicas(datos, grupo)
    n, h = datos['y'].shape
    assert h >= 1 and datos['X_futuro'].shape[:2] == (n, h)
    x = np.concatenate([
        np.repeat(historial, h, axis=0),
        np.tile(np.arange(1, h + 1, dtype=np.float32), n)[:, None],
        datos['X_futuro'].reshape(n * h, -1),
    ], axis=1)
    nombres = nombres + ['horizonte_dias'] + [f'{c}_objetivo' for c in datos['nombres_futuro']]
    assert len(nombres) == x.shape[1]
    mascara = datos['mascara_y'].ravel()
    assert np.array_equal(mascara, np.isfinite(datos['y']).ravel())
    return x, datos['y'].ravel(), mascara, nombres


def entrenar_candidato(train, validacion, grupo, profundidad, max_arboles=800):
    xt, yt, mt, nombres = expandir_horizontes(train, grupo)
    xv, yv, mv, nombres_v = expandir_horizontes(validacion, grupo)
    assert nombres == nombres_v
    assert train['fechas_objetivo'].max() < validacion['fechas_objetivo'].min()
    modelo = XGBRegressor(**BASE, max_depth=profundidad, n_estimators=max_arboles,
                          early_stopping_rounds=40)
    inicio = time.perf_counter()
    modelo.fit(xt[mt], yt[mt], eval_set=[(xv[mv], yv[mv])], verbose=False)
    segundos = time.perf_counter() - inicio
    pred = modelo.predict(xv).reshape(validacion['y'].shape)
    mae = float(np.abs(pred.ravel()[mv] - yv[mv]).mean())
    return modelo, pred, dict(grupo=grupo, max_depth=profundidad,
        max_arboles=max_arboles, arboles_elegidos=int(modelo.best_iteration + 1),
        mae_validacion=mae, segundos=segundos, caracteristicas=len(nombres),
        etiquetas_train=int(mt.sum()), etiquetas_validacion=int(mv.sum()))


def seleccionar(train, validacion, destino):
    registros = []
    for grupo in ('A', 'B'):
        for profundidad in CANDIDATOS:
            modelo, pred, fila = entrenar_candidato(train, validacion, grupo, profundidad)
            print(f"Validación {grupo}, profundidad {profundidad}: "
                  f"MAE={fila['mae_validacion']:.4f}, árboles={fila['arboles_elegidos']}", flush=True)
            registros.append(fila)
            modelo.save_model(destino / f'validacion_{grupo}_depth{profundidad}.ubj')
            np.save(destino / f'pred_validacion_{grupo}_depth{profundidad}.npy', pred,
                    allow_pickle=False)
            pd.DataFrame(modelo.evals_result()['validation_0']).to_csv(
                destino / f'curva_{grupo}_depth{profundidad}.csv', index_label='iteracion')
    resultados = pd.DataFrame(registros)
    elegidos = {}
    for grupo in ('A', 'B'):
        fila = resultados.loc[resultados.grupo.eq(grupo)].sort_values(
            ['mae_validacion', 'arboles_elegidos', 'max_depth']).iloc[0]
        elegidos[grupo] = dict(max_depth=int(fila.max_depth),
                              n_estimators=int(fila.arboles_elegidos))
    return resultados, elegidos


def escala_mase(diario, fin_train):
    precios = diario.loc[diario.fecha <= fin_train, 'precio_lima']
    diferencias = (precios - precios.shift(7)).abs().dropna()
    if diferencias.empty or diferencias.mean() <= 0:
        raise ValueError('MASE estacional no definido')
    return float(diferencias.mean())


def metricas(y, pred, mascara, escala, modelo, segmento):
    assert y.shape == pred.shape == mascara.shape
    filas = []
    for h in [None, *range(1, y.shape[1] + 1)]:
        reales = y[mascara] if h is None else y[:, h-1][mascara[:, h-1]]
        estimados = pred[mascara] if h is None else pred[:, h-1][mascara[:, h-1]]
        validos = np.isfinite(estimados)
        # Todas las alternativas deben evaluarse exactamente sobre los mismos objetivos.
        if not validos.all() or not len(reales):
            raise ValueError('Predicciones incompletas o métricas sin observaciones')
        error = estimados - reales
        filas.append(dict(segmento=segmento, modelo=modelo,
            horizonte='todos' if h is None else str(h), n=len(reales),
            MAE=float(np.abs(error).mean()), RMSE=float(np.sqrt((error ** 2).mean())),
            MASE=float(np.abs(error).mean() / escala)))
    return pd.DataFrame(filas)


def persistencia(datos):
    idx = list(datos['nombres_hist']).index('precio_lima')
    serie = datos['X_hist'][:, :, idx]
    posiciones = np.where(np.isfinite(serie), np.arange(serie.shape[1]), -1).max(axis=1)
    assert (posiciones >= 0).all()
    ultimo = serie[np.arange(len(serie)), posiciones]
    return np.repeat(ultimo[:, None], datos['y'].shape[1], axis=1)


def exportar_predicciones(datos, predicciones, segmento, destino):
    n, h = datos['y'].shape
    tabla = pd.DataFrame(dict(
        fecha_emision=np.repeat(datos['fecha_emision'], h),
        fecha_objetivo=datos['fechas_objetivo'].ravel(),
        horizonte=np.tile(np.arange(1, h + 1), n),
        observado=datos['mascara_y'].ravel(), precio_real=datos['y'].ravel()))
    for modelo, valores in predicciones.items():
        tabla[modelo] = valores.ravel()
    tabla.to_csv(destino / f'predicciones_{segmento}.csv', index=False, float_format='%.8g')


def graficar(medidas, datos_test, predicciones, destino):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    for modelo in ['persistencia', 'XGBoost_A', 'XGBoost_B']:
        parte = medidas.loc[(medidas.segmento == 'test') & (medidas.modelo == modelo)
                            & (medidas.horizonte != 'todos')]
        axes[0].plot(parte.horizonte.astype(int), parte.MAE, label=modelo)
    axes[0].set(xlabel='Horizonte (días desde D)', ylabel='MAE (S/kg)',
                title='Error de prueba por horizonte')
    axes[0].legend(fontsize=8)
    # Primer origen fijado de antemano, sin escoger por calidad de predicción.
    fechas = datos_test['fechas_objetivo'][0]
    axes[1].plot(fechas, datos_test['y'][0], label='Real', color='black')
    for nombre, valores in predicciones.items():
        axes[1].plot(fechas, valores[0], label=nombre, alpha=.8)
    axes[1].set(ylabel='S/kg', title=f"Primer origen de prueba: {datos_test['fecha_emision'][0]}")
    axes[1].tick_params(axis='x', rotation=30)
    axes[1].legend(fontsize=8)
    fig.savefig(destino / 'evaluacion.png', dpi=150)
    plt.close(fig)


def ejecutar(root=ROOT):
    entradas = root / 'data/processed/knn_90d'
    archivos = sorted(entradas.glob('*'))
    huellas = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in archivos if p.is_file()}
    destino = root / 'reports/xgboost_90d'
    destino.mkdir(parents=True, exist_ok=True)
    modelos = root / 'models/xgboost_90d'
    modelos.mkdir(parents=True, exist_ok=True)
    train = cargar_ventanas('train_interno', root)
    validacion = cargar_ventanas('validacion', root)
    busqueda, seleccion = seleccionar(train, validacion, modelos)
    busqueda.to_csv(destino / 'busqueda_validacion.csv', index=False)
    config = dict(modelo='XGBoost directo compartido entre horizontes', base=BASE,
        seleccion=seleccion, candidatos_max_depth=list(CANDIDATOS),
        limite_arboles=800, parada_temprana=40,
        criterio='MAE agregado de validación; desempate por árboles y profundidad',
        historial_dias=180, lags=list(LAGS), ventanas_resumen=list(VENTANAS),
        horizonte_dias=90, grupos={'A': 'Lima + calendario', 'B': 'A + precios regionales'},
        escalado=False, semilla=SEMILLA,
        emision='cierre D; precios hasta D-1; objetivos D+1 a D+90',
        disponibilidad='supuesto provisional, horarios pendientes de verificar',
        evaluacion='origen móvil diario; modelos sin reentrenar durante test',
        limitacion_validacion='KNN y XGBoost se seleccionan en la misma validación; '
                             'error de validación es de selección, no estimación independiente',
        versiones={n: importlib.metadata.version(n) for n in ['xgboost', 'scikit-learn', 'numpy', 'pandas']},
        hardware=dict(plataforma=platform.platform(), procesador=platform.machine(), hilos=6),
        huellas_entradas=huellas)
    # Congelar selección antes de leer valores de prueba o ajustar el modelo final.
    config_path = destino / 'configuracion_congelada.json'
    config_path.write_text(json.dumps(config, indent=2, ensure_ascii=False) + '\n')
    diario_dev = pd.read_csv(entradas / 'diario_desarrollo.csv', parse_dates=['fecha'])
    diario_final = pd.read_csv(entradas / 'diario_final.csv', parse_dates=['fecha'])
    escalas = {'validacion': escala_mase(diario_dev, '2022-07-31'),
               'test': escala_mase(diario_final, '2024-06-18')}
    train_final = cargar_ventanas('train_final', root)
    test = cargar_ventanas('test', root)
    assert train_final['fechas_objetivo'].max() < test['fechas_objetivo'].min()
    pred_val, pred_test = {'persistencia': persistencia(validacion)}, {'persistencia': persistencia(test)}
    tiempos, importancias = [], []
    for grupo in ('A', 'B'):
        parametros = seleccion[grupo]
        pred_val[f'XGBoost_{grupo}'] = np.load(modelos / f'pred_validacion_{grupo}_depth{parametros["max_depth"]}.npy')
        xt, yt, mt, nombres = expandir_horizontes(train_final, grupo)
        xp, _, _, nombres_test = expandir_horizontes(test, grupo)
        assert nombres == nombres_test
        modelo = XGBRegressor(**BASE, **parametros)
        inicio = time.perf_counter()
        modelo.fit(xt[mt], yt[mt], verbose=False)
        segundos_fit = time.perf_counter() - inicio
        inicio = time.perf_counter()
        pred_test[f'XGBoost_{grupo}'] = modelo.predict(xp).reshape(test['y'].shape)
        segundos_pred = time.perf_counter() - inicio
        modelo.save_model(modelos / f'final_{grupo}.ubj')
        # Recarga del artefacto, comprobando predicción reproducible.
        recargado = XGBRegressor()
        recargado.load_model(modelos / f'final_{grupo}.ubj')
        np.testing.assert_array_equal(recargado.predict(xp[:100]), modelo.predict(xp[:100]))
        (modelos / f'columnas_{grupo}.json').write_text(json.dumps(nombres, indent=2) + '\n')
        tiempos.append(dict(grupo=grupo, segundos_entrenamiento=segundos_fit,
                             segundos_prediccion=segundos_pred, filas_train=int(mt.sum()),
                             caracteristicas=len(nombres), **parametros))
        importancias.extend(dict(grupo=grupo, variable=n, importancia_gain=float(v))
                            for n, v in zip(nombres, modelo.feature_importances_))
        print(f'Entrenamiento final {grupo} completado en {segundos_fit:.1f}s', flush=True)
    resultados = []
    for segmento, datos, pred in [('validacion', validacion, pred_val), ('test', test, pred_test)]:
        for nombre, valores in pred.items():
            resultados.append(metricas(datos['y'], valores, datos['mascara_y'],
                                       escalas[segmento], nombre, segmento))
        exportar_predicciones(datos, pred, segmento, destino)
    medidas = pd.concat(resultados, ignore_index=True)
    medidas.to_csv(destino / 'metricas.csv', index=False)
    pd.DataFrame(tiempos).to_csv(destino / 'tiempos_finales.csv', index=False)
    pd.DataFrame(importancias).sort_values(['grupo', 'importancia_gain'], ascending=[True, False]).to_csv(
        destino / 'importancias.csv', index=False)
    graficar(medidas, test, pred_test, destino)
    resumen = medidas.loc[medidas.horizonte.eq('todos')].copy()
    por_h = medidas.loc[(medidas.segmento == 'test') & medidas.horizonte.isin(['7', '30', '60', '90'])]
    comparacion = resumen.loc[resumen.segmento.eq('test')].set_index('modelo')
    aporte = float(100 * (comparacion.loc['XGBoost_A', 'MAE'] - comparacion.loc['XGBoost_B', 'MAE'])
                    / comparacion.loc['XGBoost_A', 'MAE'])
    informe = f'''# XGBoost: pronóstico diario hasta 90 días

## Diseño ejecutado

Solo XGBoost, sin Min–Max, clima, GRU ni NBEATSx. Referencia sin aprendizaje: persistencia
del último precio Lima observado. Emisión al cierre de D; precios hasta D−1; objetivos D+1 a D+90.
La disponibilidad de publicaciones sigue siendo provisional. El test es de origen móvil:
el historial avanza, pero ni los modelos ni los donantes KNN se actualizan durante prueba.

Un modelo directo por grupo aprende f(historial, horizonte, calendario objetivo).
Produce 90 valores sin alimentar predicciones previas ni usar precios externos futuros.
Se reutilizan las ventanas de 180 días. Para limitar dimensionalidad y costo, los 3600 campos
aplanados se resumen con rezagos {LAGS}, media/desviación/fracción disponible y observada
en ventanas {VENTANAS}, fracción imputada regional y calendario. A contiene Lima/calendario;
B añade regiones y sus indicadores. Ambos usan mismas fechas y objetivos observados.
Los NaN de entrada se conservan para el manejo nativo de XGBoost; las etiquetas ausentes
se excluyen. Los 90 objetivos deben quedar dentro de su segmento.

## Selección y configuración congelada

Máximo 800 árboles, profundidades candidatas 3 y 5; hist, aprendizaje 0.05, subsample y
colsample 0.8, max_bin 128, lambda 1, semilla {SEMILLA}, seis hilos CPU.
Objetivo de entrenamiento: error cuadrático; selección/parada por MAE de validación,
paciencia 40. El refit final usa todo train y exactamente los árboles elegidos, sin eval_set test.
La tabla del artículo orienta el límite de 800 árboles/profundidad 5; no se copia como ganador.

{tabla_md(busqueda)}

configuracion_congelada.json se guarda antes de evaluar test, con versiones, hashes y selección.
KNN y XGBoost comparten validación; su error es de selección y no es una evaluación independiente.
No se cambiaron candidatos después de consultar test.

## Resultados

{tabla_md(resumen)}

MAE/RMSE en S/kg. MASE divide el MAE por el error ingenuo estacional de siete días,
calculado con pares observados del entrenamiento correspondiente en calendario regular.
Denominadores: validación {escalas['validacion']:.6f}; test {escalas['test']:.6f} S/kg.
El promedio agrega pares origen–horizonte; hay objetivos repetidos entre ventanas superpuestas.
No son observaciones independientes ni intervalos de confianza.

{tabla_md(por_h)}

Reducción relativa de MAE de B frente a A en test: **{aporte:.2f}%**.
Un valor negativo indica que añadir regiones empeoró el error. Este resultado mide aporte
predictivo en este experimento, no causalidad ni rentabilidad. Comparar además persistencia.

![Error por horizonte y primer origen de prueba](evaluacion.png)

## Artefactos y límites

Modelos recargables en models/xgboost_90d/final_A.ubj y final_B.ubj, con columnas en JSON.
Predicciones completas por emisión/horizonte, métricas 1–90, importancias gain y tiempos
medidos están junto a este informe; curvas de validación en models/xgboost_90d. La importancia gain
no establece causalidad ni garantiza estabilidad. Los tiempos dependen del hardware.
Pendientes: verificar publicación y metadatos de fuentes, revisar extremos documentales,
componente meteorológico y, si se acuerda, nuevas comparaciones de modelos.
Este backtest no es un pronóstico actualizado a la fecha actual ni garantiza utilidad a tres meses.

Documentación técnica: [XGBoost, estimador sklearn](https://xgboost.readthedocs.io/en/stable/python/sklearn_estimator.html)
y [parámetros](https://xgboost.readthedocs.io/en/stable/parameter.html).
'''
    (destino / 'informe.md').write_text(informe)
    assert huellas == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in archivos if p.is_file()}
    return dict(busqueda=busqueda, seleccion=seleccion, resumen=resumen,
                por_horizonte=por_h, tiempos=pd.DataFrame(tiempos), aporte_regional_pct=aporte)


if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    resultado = ejecutar()
    print(resultado['resumen'].to_string(index=False))
