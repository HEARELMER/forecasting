"""Experimento exploratorio de siete días: validación temporal y Min–Max para KNN."""
from pathlib import Path
import argparse
import hashlib
import json
import time

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from preprocesamiento_knn import (
    ROOT, PRECIOS, cargar_diario, imputar_knn, seleccionar_k,
    construir_ventanas, tabla_md,
)
from modelar_xgboost import (
    BASE, CANDIDATOS, entrenar_candidato, expandir_horizontes,
    escala_mase, metricas, persistencia,
)

HORIZONTE = 7
K = 10
FOLDS = (
    ('2022-07-31', '2022-08-01', '2023-03-31'),
    ('2023-03-31', '2023-04-01', '2023-11-30'),
    ('2023-11-30', '2023-12-01', '2024-06-18'),
)


def huellas_previas(root):
    rutas = [root / 'data/raw', root / 'data/interim', root / 'data/processed/knn_90d',
             root / 'models/xgboost_90d', root / 'reports/xgboost_90d']
    archivos = [p for ruta in rutas for p in ruta.rglob('*') if p.is_file()]
    archivos += list((root / 'data/processed').glob('*.csv'))
    archivos += [root / 'notebooks' / n for n in ['01_preparacion_canchan.ipynb',
                 '02_preprocesamiento_modelado.ipynb', '03_xgboost.ipynb']]
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(archivos)}


def ingenuo_semanal(datos):
    """Última observación del mismo día de semana disponible antes de D."""
    idx = list(datos['nombres_hist']).index('precio_lima')
    serie = datos['X_hist'][:, :, idx]
    pred = persistencia(datos)
    for h in range(1, datos['y'].shape[1]+1):
        salto = ((h + 1 + 6) // 7) * 7
        pos = serie.shape[1] + h - salto
        for i in range(len(serie)):
            candidatos = serie[i, np.arange(pos, -1, -7)]
            disponibles = candidatos[np.isfinite(candidatos)]
            if len(disponibles):
                pred[i, h-1] = disponibles[0]
    return pred


def decidir(busqueda):
    resumen = busqueda.groupby(['variante', 'normalizado', 'max_depth'], as_index=False).agg(
        mae_medio=('mae_validacion', 'mean'), mae_std=('mae_validacion', 'std'),
        folds=('fold', 'nunique'), arboles_mediana=('arboles_elegidos', 'median'))
    if not resumen.folds.eq(len(FOLDS)).all():
        raise ValueError('Todos los candidatos deben tener los tres folds')
    elegidos = {}
    for grupo in ('A', 'B'):
        candidatos = resumen.loc[resumen.variante.str.startswith(grupo)]
        mejor = candidatos.sort_values(['mae_medio', 'normalizado', 'max_depth']).iloc[0]
        elegidos[grupo] = dict(variante=str(mejor.variante), normalizado=bool(mejor.normalizado),
            max_depth=int(mejor.max_depth), n_estimators=max(1, int(mejor.arboles_mediana)))
    return resumen, elegidos


def validacion_temporal(diario, rutas):
    busqueda, reconstruccion, limites_folds, baselines = [], [], [], []
    # Este argumento solo contiene train original, nunca el test ya examinado.
    assert diario.fecha.max() <= pd.Timestamp('2024-06-18')
    for fold, (corte, inicio_val, fin_val) in enumerate(FOLDS, start=1):
        original = diario.loc[diario.fecha <= fin_val].reset_index(drop=True)
        limites = dict(inicio=str(original.fecha.min().date()), fin_train_interno=corte,
                       inicio_validacion=inicio_val, fin_train=fin_val)
        limites_folds.append(dict(fold=fold, **limites))
        escala = escala_mase(original, corte)
        for normalizado in (False, True):
            nombre = 'minmax' if normalizado else 'sin_escalado'
            preparado, audit = imputar_knn(original, K, corte,
                etapa=f'fold_{fold}_{nombre}', normalizar=normalizado)
            audit.to_csv(rutas['datos'] / f'vecinos_fold_{fold}_{nombre}.csv', index=False)
            _, errores, ocultados, pred_recon = seleccionar_k(original, limites,
                normalizar=normalizado, ks=(K,))
            errores['fold'], errores['normalizado'] = fold, normalizado
            reconstruccion.append(errores)
            ocultados.to_csv(rutas['datos'] / f'ocultados_fold_{fold}_{nombre}.csv', index=False)
            pred_recon.to_csv(rutas['datos'] / f'reconstruccion_fold_{fold}_{nombre}.csv', index=False)
            train = construir_ventanas(preparado, limites['inicio'], corte, horizonte=HORIZONTE)
            val = construir_ventanas(preparado, inicio_val, fin_val, horizonte=HORIZONTE)
            if not normalizado:
                for referencia, pred in [('persistencia', persistencia(val)),
                                          ('ingenuo_semanal', ingenuo_semanal(val))]:
                    medida = metricas(val['y'], pred, val['mascara_y'], escala,
                                       referencia, 'validacion')
                    medida['fold'] = fold
                    baselines.append(medida)
            for grupo in (('A', 'B') if not normalizado else ('B',)):
                variante = 'A' if grupo == 'A' else f'B_{nombre}'
                for profundidad in CANDIDATOS:
                    modelo, pred, fila = entrenar_candidato(train, val, grupo, profundidad)
                    fila.update(fold=fold, normalizado=normalizado, variante=variante)
                    busqueda.append(fila)
                    etiqueta = f'fold{fold}_{variante}_d{profundidad}'
                    modelo.save_model(rutas['modelos'] / f'{etiqueta}.ubj')
                    np.savez_compressed(rutas['datos'] / f'pred_{etiqueta}.npz',
                        pred=pred, y=val['y'], mascara_y=val['mascara_y'],
                        fecha_emision=val['fecha_emision'], fechas_objetivo=val['fechas_objetivo'])
                    pd.DataFrame(modelo.evals_result()['validation_0']).to_csv(
                        rutas['reportes'] / f'curva_{etiqueta}.csv', index_label='iteracion')
                    print(f"Fold {fold} {variante} d={profundidad}: MAE={fila['mae_validacion']:.4f}", flush=True)
    return (pd.DataFrame(busqueda), pd.concat(reconstruccion, ignore_index=True),
            pd.DataFrame(limites_folds), pd.concat(baselines, ignore_index=True))


def crear_grafico(metricas_test, destino):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    for nombre in metricas_test.modelo.unique():
        parte = metricas_test.loc[metricas_test.modelo.eq(nombre) & metricas_test.horizonte.ne('todos')]
        ax.plot(parte.horizonte.astype(int), parte.MAE, marker='o', label=nombre)
    ax.set(xlabel='Horizonte desde D (días)', ylabel='MAE (S/kg)',
           title='Pronóstico diario de la próxima semana')
    ax.set_xticks(range(1, 8))
    ax.legend(fontsize=8)
    fig.savefig(destino / 'error_por_horizonte.png', dpi=150)
    plt.close(fig)


def ejecutar(root=ROOT):
    antes = huellas_previas(root)
    rutas = dict(datos=root / 'data/processed/xgboost_7d',
                 reportes=root / 'reports/xgboost_7d', modelos=root / 'models/xgboost_7d')
    for ruta in rutas.values():
        ruta.mkdir(parents=True, exist_ok=True)
    diario, limites = cargar_diario(root)
    desarrollo = diario.loc[diario.fecha <= limites['fin_train']].reset_index(drop=True)
    busqueda, reconstruccion, folds, baselines = validacion_temporal(desarrollo, rutas)
    resumen, elegidos = decidir(busqueda)
    for tabla, nombre in [(busqueda, 'busqueda_cv'), (resumen, 'resumen_cv'),
                          (reconstruccion, 'reconstruccion_knn'), (folds, 'folds'),
                          (baselines, 'referencias_cv')]:
        tabla.to_csv(rutas['reportes'] / f'{nombre}.csv', index=False)
    config = dict(horizonte_dias=HORIZONTE, historial_dias=180, k_knn=K,
        normalizacion_candidata='Min–Max solo para distancias KNN; resultados en S/kg',
        ajuste_escala='prefijo anterior a cada fila de train; congelado en corte para validación/test',
        objetivo='reg:squarederror', criterio='media de MAE de tres folds, igual peso por fold',
        desempate='sin escalado, después menor profundidad',
        arboles_finales='mediana entera inferior de best_iteration+1 de tres folds',
        parametros_base=BASE, profundidades=list(CANDIDATOS), max_arboles=800,
        parada_temprana=40, seleccion=elegidos, folds=folds.to_dict(orient='records'),
        cortes=limites, emision='cierre D, precios hasta D-1, objetivos D+1 a D+7',
        disponibilidad='provisional, horarios de publicación pendientes',
        estado='exploratorio: el mismo periodo de test ya fue examinado con horizonte de 90 días',
        versiones=json.loads((root / 'reports/xgboost_90d/configuracion_congelada.json').read_text())['versiones'],
        huellas_previas=antes,
        huellas_codigo={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                        [Path(__file__), root / 'src/preprocesamiento_knn.py', root / 'src/modelar_xgboost.py']})
    (rutas['reportes'] / 'configuracion_congelada.json').write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + '\n')
    preparado, audit = imputar_knn(diario, K, limites['fin_train'],
        etapa='final_7d', normalizar=elegidos['B']['normalizado'])
    preparado.to_csv(rutas['datos'] / 'diario_final.csv', index=False)
    audit.to_csv(rutas['datos'] / 'vecinos_final.csv', index=False)
    train = construir_ventanas(preparado, limites['inicio'], limites['fin_train'], horizonte=HORIZONTE)
    test = construir_ventanas(preparado, limites['inicio_test'], limites['fin'], horizonte=HORIZONTE)
    assert train['fechas_objetivo'].max() < test['fechas_objetivo'].min()
    for nombre, ventanas in [('train', train), ('test', test)]:
        np.savez_compressed(rutas['datos'] / f'ventanas_{nombre}.npz', **ventanas)
    escala = escala_mase(diario, limites['fin_train'])
    predicciones = dict(persistencia=persistencia(test), ingenuo_semanal=ingenuo_semanal(test))
    tiempos = []
    for grupo in ('A', 'B'):
        opcion = elegidos[grupo]
        xt, yt, mt, nombres = expandir_horizontes(train, grupo)
        xp, _, _, nombres_test = expandir_horizontes(test, grupo)
        assert nombres == nombres_test
        modelo = XGBRegressor(**BASE, max_depth=opcion['max_depth'], n_estimators=opcion['n_estimators'])
        inicio = time.perf_counter()
        modelo.fit(xt[mt], yt[mt], verbose=False)
        segundos = time.perf_counter() - inicio
        predicciones[f'XGBoost_{grupo}'] = modelo.predict(xp).reshape(test['y'].shape)
        modelo.save_model(rutas['modelos'] / f'final_{grupo}.ubj')
        recargado = XGBRegressor()
        recargado.load_model(rutas['modelos'] / f'final_{grupo}.ubj')
        np.testing.assert_array_equal(modelo.predict(xp[:100]), recargado.predict(xp[:100]))
        (rutas['modelos'] / f'columnas_{grupo}.json').write_text(json.dumps(nombres, indent=2) + '\n')
        pd.DataFrame(dict(variable=nombres, importancia_gain=modelo.feature_importances_)).sort_values(
            'importancia_gain', ascending=False).to_csv(rutas['reportes'] / f'importancias_{grupo}.csv', index=False)
        tiempos.append(dict(grupo=grupo, segundos=segundos, filas=int(mt.sum()),
            caracteristicas=len(nombres), **opcion))
    medidas = pd.concat([metricas(test['y'], p, test['mascara_y'], escala, nombre, 'test')
                         for nombre, p in predicciones.items()], ignore_index=True)
    medidas.to_csv(rutas['reportes'] / 'metricas_test.csv', index=False)
    pd.DataFrame(tiempos).to_csv(rutas['reportes'] / 'tiempos.csv', index=False)
    n, h = test['y'].shape
    pred_tabla = pd.DataFrame(dict(fecha_emision=np.repeat(test['fecha_emision'], h),
        fecha_objetivo=test['fechas_objetivo'].ravel(), horizonte=np.tile(np.arange(1, h+1), n),
        precio_real=test['y'].ravel(), observado=test['mascara_y'].ravel(),
        **{nombre: p.ravel() for nombre, p in predicciones.items()}))
    pred_tabla.to_csv(rutas['reportes'] / 'predicciones_test.csv', index=False)
    crear_grafico(medidas, rutas['reportes'])
    observados = desarrollo[PRECIOS]
    pd.DataFrame(dict(minimo=observados.min(), maximo=observados.max())).to_csv(
        rutas['datos'] / 'rangos_train_final.csv', index_label='variable')
    assert antes == huellas_previas(root), 'Se modificó evidencia anterior'
    informe = generar_informe(resumen, elegidos, medidas, reconstruccion, train, test, escala)
    (rutas['reportes'] / 'informe.md').write_text(informe)
    print(medidas.loc[medidas.horizonte.eq('todos')].to_string(index=False), flush=True)
    return dict(cv=resumen, seleccion=elegidos, metricas=medidas, reconstruccion=reconstruccion)


def generar_informe(cv, seleccion, medidas, reconstruccion, train, test, escala):
    knn = reconstruccion.groupby(['normalizado', 'region'], as_index=False).mae.mean()
    return f'''# XGBoost diario: próximos siete días

## Cambio de alcance y diseño

Se pronostican siete precios diarios D+1 a D+7; no se cambia a frecuencia semanal.
Historial de 180 días hasta D−1, emisión al cierre D y publicación aún por verificar.
El experimento de 90 días permanece intacto. Este es un análisis **exploratorio**:
el mismo test ya fue observado y motivó revisar horizonte/preprocesamiento. No constituye
una nueva evaluación completamente independiente ni una comparación directa con el MAE global a 90 días.

## Validación temporal y normalización KNN

Tres entrenamientos expansivos con cortes 2022-07-31, 2023-03-31 y 2023-11-30;
validaciones sucesivas hasta 2023-03-31, 2023-11-30 y 2024-06-18. Todos dentro del train original.
Cada ventana de siete objetivos queda dentro del segmento, sin etiquetas que crucen cortes.
Se comparan profundidades 3/5 y KNN sin escalado/con Min–Max. k=10 se mantiene fijo
del avance anterior para aislar el efecto del escalado. El escalado no se aplica a XGBoost.

La distancia normalizada divide cada diferencia por el rango histórico de esa variable,
equivalente a Min–Max sin clipping. Las constantes usan rango 1 y los NaN siguen ausentes.
Para filas de entrenamiento los rangos se calculan solo con el prefijo anterior; para
validación y test quedan congelados al corte. Se promedian los precios originales de
los vecinos: todas las salidas se conservan en S/kg, sin normalizar el objetivo.
Los vecinos nunca proceden del futuro ni de valores imputados.

{tabla_md(cv)}

Selección por media de MAE de los tres folds (igual peso); empates: sin escalado y menor
profundidad. Árboles finales: mediana entera inferior de las tres cantidades elegidas por parada temprana.
Configuración congelada antes del nuevo test: **{json.dumps(seleccion, ensure_ascii=False)}**.
El máximo sigue siendo 800 árboles, learning rate .05, hist, seis hilos y paciencia 40.

Reconstrucción auxiliar de datos regionales: 10% observado ocultado por región/fold,
misma máscara en ambas variantes y semilla fija. Tabla: media de MAE por fold en S/kg.
Esta reconstrucción no es la métrica usada para seleccionar el pronóstico de Lima.

{tabla_md(knn)}

## Prueba exploratoria

{tabla_md(medidas.loc[medidas.horizonte.eq('todos')])}

{tabla_md(medidas.loc[medidas.horizonte.eq('7')])}

MAE/RMSE en S/kg; MASE usa denominador estacional observado de siete días en train:
{escala:.6f} S/kg. Se agregan pares origen–horizonte; los objetivos se repiten entre ventanas.
Referencia persistencia: último precio observado. Ingenuo semanal: último precio del mismo
día de semana anterior a D; si falta se busca otra semana anterior y luego persistencia.
Test utiliza {len(test['y'])} orígenes y train {len(train['y'])}; no se reentrenan modelos ni
se actualizan donantes KNN durante test, pero avanza el historial observado de cada origen.
La persistencia puede superar a XGBoost; reducir horizonte o normalizar no garantiza mejora.

![Error de uno a siete días](error_por_horizonte.png)

## Entregables y pendientes

Notebook 04, configuración congelada, curvas, errores por fold/horizonte, predicciones,
modelos recargables y auditoría de vecinos/rangos. Los originales y resultados de 90 días
se comprueban con hashes. NaN y máscaras se conservan; ningún objetivo se imputa.
Este backtest no es un pronóstico actualizado ni prueba rentabilidad. Pendientes:
horarios de publicación, incidencias documentales y clima; no se entrenaron otros modelos.

Referencias técnicas: [MinMaxScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.MinMaxScaler.html)
y [validación temporal](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html).
Se usan cortes explícitos de calendario, no TimeSeriesSplit sobre ventanas superpuestas.
'''


if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    ejecutar()
