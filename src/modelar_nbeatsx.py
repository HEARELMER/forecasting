"""NBEATSx oficial sobre ventanas auditadas: siete días y tres semillas, sin nuevo test."""
from pathlib import Path
import argparse
import copy
import hashlib
import importlib.metadata
import json
import logging
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from neuralforecast.models import NBEATSx

from preprocesamiento_knn import (
    ROOT, REGIONES, CALENDARIO, SEMILLA, cargar_diario, imputar_knn,
    construir_ventanas, tabla_md,
)
from preparar_precios_canchan import agregar_calendario
from modelar_xgboost import metricas, escala_mase, persistencia
from comparar_historiales import cargar_train, dividir_fold, huellas_evidencia
from experimentar_xgboost_7d import FOLDS

HISTORIAL = 7
SEMILLAS = (SEMILLA, SEMILLA + 1, SEMILLA + 2)
MAX_PASOS = 600
VALIDAR_CADA = 25
PACIENCIA = 6
BATCH = 128
CONFIG_RED = dict(h=8, input_size=HISTORIAL, stack_types=['identity', 'exogenous'],
                  n_blocks=[2, 1], mlp_units=[[64, 64], [64, 64]],
                  dropout_prob_theta=.1, activation='ReLU', scaler_type='identity')


def nombres_historicos(grupo):
    if grupo not in ('A', 'B'):
        raise ValueError('Grupo debe ser A o B')
    nombres = ['observado_lima']
    if grupo == 'B':
        for region in REGIONES:
            nombres += [f'precio_{region}', f'disponible_{region}',
                        f'observado_{region}', f'imputado_{region}']
    return nombres


def normalizar_calendario(x):
    return (x - np.array([0, 1, 1, 0], dtype=np.float32)) / np.array(
        [6, 11, 365, 1], dtype=np.float32)


def preparar_tensores(datos, grupo):
    """Escala por ventana, solo con Lima histórico; nunca con etiquetas o futuro."""
    nombres = list(datos['nombres_hist'])
    historia = datos['X_hist'][:, -HISTORIAL:]
    lima = historia[:, :, nombres.index('precio_lima')]
    observado = np.isfinite(lima)
    cantidad = observado.sum(axis=1, keepdims=True)
    divisor = np.maximum(cantidad, 1)
    centro = np.where(observado, lima, 0.).sum(axis=1, keepdims=True) / divisor
    var = np.where(observado, (lima - centro) ** 2, 0.).sum(axis=1, keepdims=True) / divisor
    escala = np.where(cantidad > 0, np.maximum(np.sqrt(var), .05), 1.)
    insample = np.where(observado, (lima - centro) / escala, 0.)
    historicos = [observado.astype(np.float32)]
    if grupo == 'B':
        for region in REGIONES:
            precio = historia[:, :, nombres.index(f'precio_{region}')]
            valido = np.isfinite(precio)
            historicos.extend([np.where(valido, (precio-centro) / escala, 0.), valido,
                historia[:, :, nombres.index(f'observado_precio_{region}')],
                historia[:, :, nombres.index(f'imputado_{region}')]])
    columnas_calendario = [nombres.index(c) for c in CALENDARIO]
    calendario_hist = historia[:, :, columnas_calendario]
    calendario_d, _ = agregar_calendario(pd.DataFrame({'fecha': pd.to_datetime(datos['fecha_emision'])}))
    calendario_d = calendario_d[CALENDARIO].to_numpy(dtype=np.float32)[:, None, :]
    calendario = np.concatenate([calendario_hist, calendario_d, datos['X_futuro']], axis=1)
    assert calendario.shape[1:] == (HISTORIAL + 8, 4)
    assert (datos['fechas_objetivo'][:, 0]
            == datos['fecha_emision'] + np.timedelta64(1, 'D')).all()
    arrays = dict(insample_y=insample[:, :, None], insample_mask=observado[:, :, None],
        hist_exog=np.stack(historicos, axis=-1), futr_exog=normalizar_calendario(calendario),
        centro=centro, escala=escala,
        y=np.where(datos['mascara_y'], datos['y'], 0.), mascara_y=datos['mascara_y'])
    tensores = {k: torch.as_tensor(v, dtype=torch.float32) for k, v in arrays.items()}
    assert all(torch.isfinite(v).all() for v in tensores.values())
    return tensores


def crear_modelo(grupo, semilla):
    torch.manual_seed(semilla)
    return NBEATSx(**CONFIG_RED, hist_exog_list=nombres_historicos(grupo),
                   futr_exog_list=CALENDARIO, random_seed=semilla)


def pasar_modelo(modelo, datos, indices):
    entrada = {k: datos[k][indices] for k in ['insample_y', 'insample_mask', 'hist_exog', 'futr_exog']}
    entrada['stat_exog'] = None
    salida = modelo(entrada).squeeze(-1)
    # D es un paso puente sin etiqueta: solo D+1…D+7 participan en pérdida/métricas.
    return salida[:, 1:] * datos['escala'][indices] + datos['centro'][indices]


def perdida_enmascarada(pred, real, mascara):
    return ((pred-real).abs() * mascara).sum() / mascara.sum().clamp_min(1.)


def predecir(modelo, datos):
    modelo.eval()
    partes = []
    with torch.no_grad():
        for i in range(0, len(datos['y']), 512):
            partes.append(pasar_modelo(modelo, datos, slice(i, i+512)).numpy())
    return np.concatenate(partes)


def entrenar(train, validacion, grupo, semilla, max_pasos=MAX_PASOS, pasos_fijos=None):
    modelo = crear_modelo(grupo, semilla)
    optimizador = torch.optim.Adam(modelo.parameters(), lr=.001, weight_decay=.0001)
    generador = torch.Generator().manual_seed(semilla)
    curvas, mejor, paso_mejor, paciencia = [], np.inf, 0, 0
    estado_mejor = None
    inicio = time.perf_counter()
    limite = pasos_fijos if pasos_fijos is not None else max_pasos
    if pasos_fijos is None and validacion is None:
        raise ValueError('Se requiere validación o una cantidad fija de pasos')
    for paso in range(1, limite+1):
        modelo.train()
        indices = torch.randint(len(train['y']), (min(BATCH, len(train['y'])),), generator=generador)
        optimizador.zero_grad()
        pred = pasar_modelo(modelo, train, indices)
        loss = perdida_enmascarada(pred, train['y'][indices], train['mascara_y'][indices])
        if not torch.isfinite(loss):
            raise ValueError('Pérdida no finita')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.)
        optimizador.step()
        if pasos_fijos is None and (paso % VALIDAR_CADA == 0 or paso == limite):
            pred_val = predecir(modelo, validacion)
            mascara = validacion['mascara_y'].numpy().astype(bool)
            mae = float(np.abs(pred_val[mascara]-validacion['y'].numpy()[mascara]).mean())
            curvas.append(dict(paso=paso, mae_validacion=mae, perdida_batch=float(loss.detach())))
            if mae < mejor - .00001:
                mejor, paso_mejor, paciencia = mae, paso, 0
                estado_mejor = copy.deepcopy(modelo.state_dict())
            else:
                paciencia += 1
            if paciencia >= PACIENCIA:
                break
    if pasos_fijos is None:
        modelo.load_state_dict(estado_mejor)
    else:
        paso_mejor = limite
    return modelo, pd.DataFrame(curvas), dict(paso_elegido=paso_mejor,
        pasos_ejecutados=paso, segundos=time.perf_counter()-inicio,
        parametros=sum(p.numel() for p in modelo.parameters()))


def cargar_checkpoint(ruta):
    datos = torch.load(ruta, map_location='cpu', weights_only=True)
    modelo = crear_modelo(datos['grupo'], datos['semilla'])
    modelo.load_state_dict(datos['state_dict'])
    modelo.eval()
    return modelo


def huellas_anteriores(root):
    huellas = huellas_evidencia(root)
    for nombre in ['data/processed/historiales_7d', 'reports/historiales_7d', 'models/historiales_7d']:
        for p in sorted((root / nombre).rglob('*')):
            if p.is_file():
                huellas[str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()
    p = root / 'notebooks/05_comparacion_historiales.ipynb'
    huellas[str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return huellas


def ejecutar(root=ROOT):
    logging.getLogger('lightning.fabric.utilities.seed').setLevel(logging.ERROR)
    logging.getLogger('pytorch_lightning.utilities.seed').setLevel(logging.ERROR)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    antes = huellas_anteriores(root)
    rutas = {n: root / p / 'nbeatsx_7d' for n, p in
             [('datos', 'data/processed'), ('modelos', 'models'), ('reportes', 'reports')]}
    for ruta in rutas.values():
        ruta.mkdir(parents=True, exist_ok=True)
    diario, _ = cargar_diario(root)
    diario = diario.loc[diario.fecha <= '2024-06-18'].reset_index(drop=True)
    comunes = cargar_train(root)
    registros, todas_metricas, medias_semillas = [], [], []
    for fold, (corte, inicio, fin) in enumerate(FOLDS, start=1):
        original = diario.loc[diario.fecha <= fin].reset_index(drop=True)
        preparado, auditoria = imputar_knn(original, 10, corte, etapa=f'nbeatsx_fold{fold}')
        auditoria.to_csv(rutas['datos'] / f'vecinos_fold{fold}.csv', index=False)
        train = construir_ventanas(preparado, '2015-01-02', corte, horizonte=7)
        val = construir_ventanas(preparado, inicio, fin, horizonte=7)
        train_comun, val_comun = dividir_fold(comunes, corte, inicio, fin)
        np.testing.assert_array_equal(train['y'], train_comun['y'])
        np.testing.assert_array_equal(val['y'], val_comun['y'])
        np.testing.assert_array_equal(val['fecha_emision'], val_comun['fecha_emision'])
        np.savez_compressed(rutas['datos'] / f'validacion_fold{fold}.npz',
            y=val['y'], mascara_y=val['mascara_y'], fechas_objetivo=val['fechas_objetivo'],
            fecha_emision=val['fecha_emision'], persistencia=persistencia(val))
        escala = escala_mase(original, corte)
        for grupo in ('A', 'B'):
            train_t, val_t = preparar_tensores(train, grupo), preparar_tensores(val, grupo)
            pred_semillas = []
            for semilla in SEMILLAS:
                modelo, curva, detalles = entrenar(train_t, val_t, grupo, semilla)
                pred = predecir(modelo, val_t)
                pred_semillas.append(pred)
                medidas = metricas(val['y'], pred, val['mascara_y'], escala,
                    f'NBEATSx_{grupo}', 'validacion')
                medidas['fold'], medidas['semilla'], medidas['grupo'] = fold, semilla, grupo
                todas_metricas.append(medidas)
                fila = medidas.iloc[0].to_dict()
                fila.update(detalles)
                fila['ventanas_train_sin_lima_7d'] = int((train_t['insample_mask'].sum(dim=(1, 2)) == 0).sum())
                fila['ventanas_validacion_sin_lima_7d'] = int((val_t['insample_mask'].sum(dim=(1, 2)) == 0).sum())
                registros.append(fila)
                etiqueta = f'fold{fold}_{grupo}_seed{semilla}'
                torch.save(dict(state_dict=modelo.state_dict(), grupo=grupo, semilla=semilla),
                           rutas['modelos'] / f'{etiqueta}.pt')
                curva.to_csv(rutas['reportes'] / f'curva_{etiqueta}.csv', index=False)
                np.save(rutas['datos'] / f'pred_{etiqueta}.npy', pred, allow_pickle=False)
                print(f'Fold {fold} NBEATSx {grupo}, semilla {semilla}: '
                      f'MAE={fila["MAE"]:.4f}, paso={detalles["paso_elegido"]}', flush=True)
            # Se reporta aparte: promediar predicciones no equivale a promediar errores.
            ensamble = np.mean(pred_semillas, axis=0)
            np.save(rutas['datos'] / f'ensamble_fold{fold}_{grupo}.npy', ensamble, allow_pickle=False)
            medidas_ens = metricas(val['y'], ensamble, val['mascara_y'], escala,
                f'NBEATSx_{grupo}_ensamble', 'validacion')
            medidas_ens['fold'] = fold
            medias_semillas.append(medidas_ens)
    resultados = pd.DataFrame(registros)
    resumen = resultados.groupby('grupo', as_index=False).agg(MAE_cv=('MAE', 'mean'),
        RMSE_cv=('RMSE', 'mean'), MASE_cv=('MASE', 'mean'),
        entrenamientos=('MAE', 'size'), parametros=('parametros', 'first'))
    por_semilla = resultados.groupby(['grupo', 'semilla'], as_index=False).MAE.mean()
    dispersion = por_semilla.groupby('grupo', as_index=False).MAE.std().rename(columns={'MAE': 'std_entre_semillas'})
    resumen = resumen.merge(dispersion, on='grupo')
    elegida = resumen.sort_values(['MAE_cv', 'grupo']).iloc[0].grupo
    comparacion = resumen.assign(modelo=lambda d: 'NBEATSx_' + d.grupo)[['modelo', 'MAE_cv']]
    xgb = pd.read_csv(root / 'reports/historiales_7d/resumen_cv.csv')
    mae_xgb = float(xgb.loc[xgb.historial_dias.eq(7), 'MAE_cv'].iloc[0])
    ref = pd.read_csv(root / 'reports/historiales_7d/persistencia_cv.csv', dtype={'horizonte': str})
    mae_ref = float(ref.loc[ref.horizonte.eq('todos'), 'MAE'].mean())
    comparacion = pd.concat([pd.DataFrame([dict(modelo='persistencia', MAE_cv=mae_ref),
        dict(modelo='XGBoost_A_historial7', MAE_cv=mae_xgb)]), comparacion], ignore_index=True)
    for tabla, nombre in [(resultados, 'resultados_folds_semillas'), (resumen, 'resumen_cv'),
                          (por_semilla, 'promedios_semillas'), (comparacion, 'comparacion'),
                          (pd.concat(todas_metricas, ignore_index=True), 'metricas_por_horizonte'),
                          (pd.concat(medias_semillas, ignore_index=True), 'metricas_ensamble')]:
        tabla.to_csv(rutas['reportes'] / f'{nombre}.csv', index=False)
    pasos_finales = {g: max(1, int(resultados.loc[resultados.grupo.eq(g), 'paso_elegido'].median()))
                     for g in ('A', 'B')}
    config = dict(implementacion='neuralforecast.models.NBEATSx oficial; bucle PyTorch sobre ventanas auditadas',
        red=CONFIG_RED, historial_dias=HISTORIAL, horizonte_dias=7, paso_puente='D excluido de pérdida y métricas',
        semillas=list(SEMILLAS), max_pasos=MAX_PASOS, batch=BATCH, validar_cada=VALIDAR_CADA,
        paciencia=PACIENCIA, optimizador='Adam', learning_rate=.001, weight_decay=.0001,
        clip_grad_norm=1., normalizacion='media/std Lima de cada ventana; std mínima 0.05; calendario por constantes',
        faltantes='cero neutro solo en tensores de entrada con máscaras; objetivos nunca imputados',
        ventana_sin_lima='centro=0, escala=1 y máscara histórica completamente cero; sin recurrir a días anteriores',
        folds=[dict(corte=c, inicio_validacion=i, fin_validacion=f) for c, i, f in FOLDS],
        exogenas={'A': nombres_historicos('A'), 'B': nombres_historicos('B'), 'futuras': CALENDARIO},
        seleccion_grupo=str(elegida), pasos_finales=pasos_finales,
        criterio='MAE medio entre tres folds y tres semillas; no se selecciona la mejor semilla',
        test_evaluado=False, estado='comparación exploratoria, test previo ya conocido',
        versiones={n: importlib.metadata.version(n) for n in ['neuralforecast', 'torch', 'pytorch-lightning', 'numpy', 'pandas']},
        hilos_cpu=2, huellas_anteriores=antes,
        sha256_implementacion=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (rutas['reportes'] / 'configuracion.json').write_text(json.dumps(config, indent=2, ensure_ascii=False) + '\n')
    refits = []
    for grupo in ('A', 'B'):
        train_t = preparar_tensores(comunes, grupo)
        for semilla in SEMILLAS:
            modelo, _, detalles = entrenar(train_t, None, grupo, semilla, pasos_fijos=pasos_finales[grupo])
            archivo = rutas['modelos'] / f'final_{grupo}_seed{semilla}.pt'
            torch.save(dict(state_dict=modelo.state_dict(), grupo=grupo, semilla=semilla), archivo)
            modelo.eval()
            recargado = cargar_checkpoint(archivo)
            with torch.no_grad():
                torch.testing.assert_close(pasar_modelo(modelo, train_t, slice(0, 4)),
                                           pasar_modelo(recargado, train_t, slice(0, 4)), rtol=0, atol=0)
            refits.append(dict(grupo=grupo, semilla=semilla, **detalles))
    pd.DataFrame(refits).to_csv(rutas['reportes'] / 'refits.csv', index=False)
    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    ax.bar(comparacion.modelo, comparacion.MAE_cv)
    ax.set(ylabel='MAE medio de validación (S/kg)', title='Mismos periodos, siete días de historial y pronóstico')
    ax.tick_params(axis='x', rotation=12)
    fig.savefig(rutas['reportes'] / 'comparacion.png', dpi=150)
    plt.close(fig)
    (rutas['reportes'] / 'informe.md').write_text(generar_informe(resumen, comparacion, config))
    assert antes == huellas_anteriores(root), 'Se modificó evidencia anterior'
    print(comparacion.to_string(index=False), flush=True)
    return dict(resumen=resumen, comparacion=comparacion, configuracion=config)


def generar_informe(resumen, comparacion, config):
    return f'''# NBEATSx: primeros resultados con siete días

## Diseño ejecutado

Implementación oficial neuralforecast {config['versiones']['neuralforecast']}, PyTorch CPU.
Se entrena su clase NBEATSx con un bucle PyTorch explícito sobre las mismas ventanas
auditadas usadas por XGBoost, para conservar máscaras y fechas. No se usa NeuralForecast.fit
ni se sustituye la arquitectura por una red distinta. Historial de siete días hasta D−1,
pronóstico D+1 a D+7, emisión al cierre D. Internamente h=8, pero el paso D se descarta
y no recibe etiqueta ni participa en pérdida/métricas. Solo el calendario futuro es conocido.
La disponibilidad de precios hasta D−1 sigue pendiente de verificación.

A: Lima y calendario. B: A más precios regionales históricos KNN k=10 sin Min–Max,
donantes congelados al corte de cada fold, máscaras de disponibilidad/observación/imputación.
No se fabrican valores objetivo. Los NaN de entrada se representan con cero neutro
normalizado y máscaras; la media/desviación se calcula exclusivamente con Lima observado
de cada ventana, con desviación mínima 0.05 S/kg. Regiones usan esa misma escala.
Si no hay ningún precio Lima en los siete días, se usan centro 0 y escala 1 con máscara
histórica completamente cero; no se buscan precios fuera del historial ni se inventan etiquetas.
Los conteos de esas ventanas se guardan en resultados_folds_semillas.csv.
Calendario se divide por constantes conocidas. No se ajusta ningún escalador con validación/test.

## Configuración y validación

Tres folds expansivos iguales a los anteriores y tres semillas por grupo: {SEMILLAS}.
Arquitectura pequeña, stacks identity/exogenous, bloques [2,1], MLP [64,64] por stack,
ReLU, dropout 0.1. Adam lr=.001, weight decay=.0001, batch 128, gradiente máximo 1.
Pérdida MAE en S/kg enmascarada. Hasta {MAX_PASOS} actualizaciones (no épocas),
validación cada {VALIDAR_CADA} y paciencia {PACIENCIA} verificaciones.
Se conserva el checkpoint de menor MAE por semilla/fold. No se busca la mejor semilla.
No se copiaron los 30 stacks/512 neuronas/500 épocas del artículo como configuración ganadora.

## Resultados de selección

{tabla_md(resumen)}

MAE/RMSE en S/kg. MASE utiliza el denominador estacional observado de siete días
del entrenamiento de cada fold. std_entre_semillas es la dispersión de tres promedios
temporales; no un intervalo de confianza. Cada grupo comprende nueve entrenamientos.

{tabla_md(comparacion)}

NBEATSx muestra media de errores de tres semillas y tres folds; XGBoost usa su semilla
fija anterior y persistencia no requiere entrenamiento. Las fechas, objetivos, máscaras
y pesos de los folds son los mismos. Las arquitecturas y presupuestos computacionales
no son iguales: esta es una primera comparación, no una búsqueda exhaustiva equiparada.
Las métricas del ensamble de tres predicciones se guardan aparte; no se confunden
con promediar errores individuales. El grupo seleccionado es {config['seleccion_grupo']}.

![Comparación en validación](comparacion.png)

## Artefactos y límites

Modelos/predicciones por fold y semilla, curvas, auditorías KNN, configuraciones,
tiempos y seis modelos finales reajustados con todo train. Pasos finales por grupo:
{config['pasos_finales']}, mediana de los nueve checkpoints de validación.
Los checkpoints finales se recargan y verifican contra las predicciones originales.

**No se volvió a evaluar test.** Su periodo ya había sido examinado; el historial de siete
días se eligió previamente en estos mismos folds y los resultados son de selección exploratoria,
no evidencia independiente de mejora ni garantía de rendimiento futuro. Los objetivos se
repiten en ventanas superpuestas. Se conservan por hashes los resultados previos.
Clima y GRU siguen pendientes. No se produjo un pronóstico actualizado ni recomendaciones económicas.

Fuente técnica: [NBEATSx oficial](https://nixtlaverse.nixtla.io/neuralforecast/models.nbeatsx.html)
y [código de la arquitectura](https://github.com/Nixtla/neuralforecast/blob/main/neuralforecast/models/nbeatsx.py).
'''


if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    ejecutar()
