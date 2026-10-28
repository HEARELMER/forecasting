"""KNN temporal y ventanas diarias; sin escalado ni entrenamiento de modelos."""
from pathlib import Path
import argparse
import hashlib
import importlib.metadata
import json

import numpy as np
import pandas as pd

from preparar_precios_canchan import agregar_calendario

ROOT = Path(__file__).resolve().parents[1]
REGIONES = ['ayacucho', 'junin', 'huanuco']
PRECIOS = ['precio_lima'] + [f'precio_{r}' for r in REGIONES]
CALENDARIO = ['dia_semana', 'mes', 'dia_del_anio', 'es_feriado']
KS = (3, 5, 10)
SEMILLA = 20261028
HISTORIAL = 180
HORIZONTE = 90


def cargar_diario(root=ROOT):
    train = pd.read_csv(root / 'data/processed/train.csv', parse_dates=['fecha'])
    test = pd.read_csv(root / 'data/processed/test.csv', parse_dates=['fecha'])
    assert len(train) == 3428 and len(test) == 858
    assert train.fecha.max() == pd.Timestamp('2024-06-18')
    assert test.fecha.min() == pd.Timestamp('2024-06-19')
    diario = pd.read_csv(root / 'data/interim/cobertura_calendario_diario.csv',
                         parse_dates=['fecha'])
    assert diario.fecha.is_unique and diario.fecha.is_monotonic_increasing
    assert diario.fecha.diff().dropna().eq(pd.Timedelta(days=1)).all()
    esperado = pd.concat([train, test], ignore_index=True).set_index('fecha')[PRECIOS]
    pd.testing.assert_frame_equal(diario.set_index('fecha').loc[esperado.index, PRECIOS],
                                  esperado, check_dtype=False)
    diario, _ = agregar_calendario(diario)
    for precio in PRECIOS:
        diario[f'observado_{precio}'] = diario[precio].notna().astype('int8')
    for region in REGIONES:
        diario[f'ausente_{region}'] = diario[f'precio_{region}'].isna().astype('int8')
    limites = {
        'inicio': str(diario.fecha.min().date()),
        'fin_train_interno': str(train.iloc[-687].fecha.date()),
        'inicio_validacion': str(train.iloc[-686].fecha.date()),
        'fin_train': str(train.fecha.max().date()),
        'inicio_test': str(test.fecha.min().date()),
        'fin': str(test.fecha.max().date()),
    }
    assert limites['inicio_validacion'] == '2022-08-01'
    assert int(diario.precio_lima.isna().sum()) == 28
    return diario, limites


def imputar_knn(original, k, fin_donantes, consultas=None, etapa='', normalizar=False):
    """Distancia nan-euclídea en otros precios originales; donantes anteriores."""
    valores = original[PRECIOS].to_numpy(dtype=float)
    fechas = original.fecha.to_numpy(dtype='datetime64[ns]')
    corte = np.datetime64(pd.Timestamp(fin_donantes), 'ns')
    resultado = original.copy()
    auditoria = []
    if normalizar:
        acumulado = pd.DataFrame(valores)
        minimos = acumulado.expanding().min().to_numpy()
        maximos = acumulado.expanding().max().to_numpy()
        fin_banco = int(np.searchsorted(fechas, corte, side='right'))
    for j, region in enumerate(REGIONES, start=1):
        marca = f'imputado_{region}'
        resultado[marca] = np.int8(0)
        otras = [i for i in range(len(PRECIOS)) if i != j]
        indices = np.flatnonzero(np.isnan(valores[:, j]))
        if consultas is not None:
            indices = np.intersect1d(indices, consultas.get(region, []))
        for i in indices:
            donantes = np.flatnonzero((fechas < fechas[i]) & (fechas <= corte)
                                      & np.isfinite(valores[:, j]))
            disponibles = np.isfinite(valores[donantes][:, otras]) & np.isfinite(valores[i, otras])
            n = disponibles.sum(axis=1)
            diferencias = np.where(disponibles,
                                    valores[donantes][:, otras] - valores[i, otras], 0.)
            fin_escala = min(i, fin_banco) if normalizar else 0
            if normalizar and fin_escala:
                amplitud = maximos[fin_escala-1, otras] - minimos[fin_escala-1, otras]
                amplitud = np.where(np.isfinite(amplitud) & (amplitud > 0), amplitud, 1.)
                diferencias = diferencias / amplitud
            distancias = np.full(len(donantes), np.inf)
            np.sqrt(np.divide(len(otras) * (diferencias ** 2).sum(axis=1), n,
                              out=np.full(len(n), np.inf), where=n > 0), out=distancias)
            orden = np.argsort(distancias, kind='stable')
            elegidos = orden[np.isfinite(distancias[orden])][:k]
            vecinos = donantes[elegidos]
            if len(vecinos):
                assert (fechas[vecinos] < fechas[i]).all()
                assert (fechas[vecinos] <= corte).all()
                resultado.loc[resultado.index[i], PRECIOS[j]] = valores[vecinos, j].mean()
                resultado.loc[resultado.index[i], marca] = 1
            auditoria.append(dict(
                etapa=etapa, fecha=str(pd.Timestamp(fechas[i]).date()), region=region,
                k=k, normalizado=normalizar,
                fecha_fin_ajuste_escala=(str(pd.Timestamp(fechas[fin_escala-1]).date())
                                        if fin_escala else ''),
                vecinos_usados=len(vecinos),
                fechas_donantes='|'.join(str(pd.Timestamp(fechas[v]).date()) for v in vecinos),
                fecha_max_donante=(str(pd.Timestamp(fechas[vecinos].max()).date())
                                   if len(vecinos) else ''),
                valor_imputado=(float(valores[vecinos, j].mean()) if len(vecinos) else np.nan)))
    for precio in PRECIOS:
        observados = original[precio].notna()
        np.testing.assert_array_equal(resultado.loc[observados, precio],
                                      original.loc[observados, precio])
    return resultado, pd.DataFrame(auditoria)


def seleccionar_k(diario, limites, normalizar=False, ks=KS):
    # No se recibe ninguna fila de test para seleccionar hiperparámetros.
    desarrollo = diario.loc[diario.fecha <= limites['fin_train']].reset_index(drop=True)
    rng = np.random.default_rng(SEMILLA)
    oculto = desarrollo.copy()
    consultas, mascara = {}, []
    for region in REGIONES:
        precio = f'precio_{region}'
        candidatos = np.flatnonzero((desarrollo.fecha >= limites['inicio_validacion'])
                                    & desarrollo[precio].notna())
        cantidad = max(1, int(np.floor(.1 * len(candidatos))))
        consultas[region] = np.sort(rng.choice(candidatos, cantidad, replace=False))
        for i in consultas[region]:
            mascara.append(dict(fecha=str(desarrollo.loc[i, 'fecha'].date()),
                                 region=region, valor_real=float(desarrollo.loc[i, precio])))
        oculto.loc[consultas[region], precio] = np.nan
    resultados, predicciones = [], []
    for k in ks:
        estimado, _ = imputar_knn(oculto, k, limites['fin_train_interno'], consultas,
                                 'seleccion', normalizar=normalizar)
        for region in REGIONES:
            idx = consultas[region]
            reales = desarrollo.loc[idx, f'precio_{region}'].to_numpy()
            pred = estimado.loc[idx, f'precio_{region}'].to_numpy()
            validos = np.isfinite(pred)
            resultados.append(dict(k=k, region=region, ocultados=len(idx),
                                   reconstruidos=int(validos.sum()),
                                   mae=float(np.abs(pred[validos] - reales[validos]).mean())
                                   if validos.any() else np.nan))
            for i, real, valor in zip(idx, reales, pred):
                predicciones.append(dict(k=k, region=region,
                                         fecha=str(desarrollo.loc[i, 'fecha'].date()),
                                         valor_real=float(real), valor_estimado=float(valor)))
    errores = pd.DataFrame(resultados)
    assert errores.reconstruidos.eq(errores.ocultados).all(), 'Comparación KNN incompleta'
    ranking = errores.groupby('k', as_index=False).mae.mean().sort_values(['mae', 'k'])
    return int(ranking.iloc[0].k), errores, pd.DataFrame(mascara), pd.DataFrame(predicciones)


def preparar_versiones(diario, limites, k):
    desarrollo = diario.loc[diario.fecha <= limites['fin_train']].reset_index(drop=True)
    dev, audit_dev = imputar_knn(desarrollo, k, limites['fin_train_interno'], etapa='desarrollo')
    final, audit_final = imputar_knn(diario, k, limites['fin_train'], etapa='final')
    return {'desarrollo': dev, 'final': final}, pd.concat([audit_dev, audit_final], ignore_index=True)


def resumir_cobertura(diario, versiones, limites):
    filas = []
    for version, preparado in versiones.items():
        original = diario.loc[preparado.index]
        segmentos = [('train_interno', limites['inicio'], limites['fin_train_interno']),
                     ('validacion', limites['inicio_validacion'], limites['fin_train'])]
        if version == 'final':
            segmentos = [('train_final', limites['inicio'], limites['fin_train']),
                         ('test', limites['inicio_test'], limites['fin'])]
        for segmento, inicio, fin in segmentos:
            seleccion = preparado.fecha.between(inicio, fin)
            for region in REGIONES:
                precio = f'precio_{region}'
                filas.append(dict(version=version, segmento=segmento, region=region,
                    dias=int(seleccion.sum()),
                    observados=int(original.loc[seleccion, precio].notna().sum()),
                    cobertura_original_pct=float(original.loc[seleccion, precio].notna().mean() * 100),
                    imputados=int(preparado.loc[seleccion, f'imputado_{region}'].sum()),
                    faltantes_restantes=int(preparado.loc[seleccion, precio].isna().sum())))
    return pd.DataFrame(filas)


def construir_ventanas(diario, inicio_objetivos, fin_objetivos, horizonte=HORIZONTE):
    if not isinstance(horizonte, int) or horizonte < 1:
        raise ValueError('El horizonte debe ser un entero positivo')
    observados = [f'observado_{p}' for p in PRECIOS]
    imputados = [f'imputado_{r}' for r in REGIONES]
    ausentes = [f'ausente_{r}' for r in REGIONES]
    nombres_hist = PRECIOS + CALENDARIO + observados + imputados + ausentes
    matriz = diario[nombres_hist].to_numpy(dtype=np.float32)
    calendario = diario[CALENDARIO].to_numpy(dtype=np.float32)
    precios = diario.precio_lima.to_numpy(dtype=np.float32)
    fechas = diario.fecha.to_numpy(dtype='datetime64[D]')
    inicio, fin = np.datetime64(inicio_objetivos), np.datetime64(fin_objetivos)
    origenes = [i for i in range(HISTORIAL, len(diario) - horizonte)
                if fechas[i + 1] >= inicio and fechas[i + horizonte] <= fin]
    assert origenes, 'No hay ventanas para este segmento'
    x = np.stack([matriz[i-HISTORIAL:i] for i in origenes])
    futuro = np.stack([calendario[i+1:i+horizonte+1] for i in origenes])
    y = np.stack([precios[i+1:i+horizonte+1] for i in origenes])
    objetivos = np.stack([fechas[i+1:i+horizonte+1] for i in origenes])
    origen = fechas[origenes]
    ult_hist = fechas[np.array(origenes)-1]
    assert (ult_hist == origen - np.timedelta64(1, 'D')).all()
    assert (objetivos[:, 0] == origen + np.timedelta64(1, 'D')).all()
    assert (objetivos[:, -1] == origen + np.timedelta64(horizonte, 'D')).all()
    assert (objetivos >= inicio).all() and (objetivos <= fin).all()
    tabular = np.concatenate([x.reshape(len(x), -1), futuro.reshape(len(x), -1)], axis=1)
    nombres_tab = ([f'{c}_lag_{lag}' for lag in range(HISTORIAL, 0, -1) for c in nombres_hist]
                   + [f'{c}_h_{h}' for h in range(1, horizonte + 1) for c in CALENDARIO])
    return dict(X_hist=x, X_futuro=futuro, y=y, mascara_y=np.isfinite(y),
                mascara_X_hist=np.isfinite(x), X_tabular=tabular,
                fecha_emision=origen, fecha_ultimo_precio_permitido=ult_hist,
                fechas_objetivo=objetivos, nombres_hist=np.array(nombres_hist),
                nombres_futuro=np.array(CALENDARIO), nombres_tabular=np.array(nombres_tab))


def huellas_entrada(root):
    rutas = list((root / 'data/raw').glob('*')) + list((root / 'data/interim').glob('*.csv'))
    rutas += [root / f'data/processed/{n}.csv' for n in ['train', 'test', 'resumen_split']]
    rutas += [root / 'notebooks/01_preparacion_canchan.ipynb']
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(rutas) if p.is_file()}


def ejecutar(root=ROOT):
    antes = huellas_entrada(root)
    diario, limites = cargar_diario(root)
    k, errores, mascara, predicciones = seleccionar_k(diario, limites)
    versiones, auditoria = preparar_versiones(diario, limites, k)
    cobertura = resumir_cobertura(diario, versiones, limites)
    destino = root / 'data/processed/knn_90d'
    destino.mkdir(parents=True, exist_ok=True)
    for nombre, tabla in versiones.items():
        tabla.to_csv(destino / f'diario_{nombre}.csv', index=False, float_format='%.10g')
    errores.to_csv(destino / 'seleccion_k.csv', index=False)
    mascara.to_csv(destino / 'valores_ocultados.csv', index=False)
    predicciones.to_csv(destino / 'reconstruccion_validacion.csv', index=False)
    auditoria.to_csv(destino / 'auditoria_vecinos.csv', index=False)
    cobertura.to_csv(destino / 'cobertura.csv', index=False)
    segmentos = [
        ('train_interno', 'desarrollo', limites['inicio'], limites['fin_train_interno']),
        ('validacion', 'desarrollo', limites['inicio_validacion'], limites['fin_train']),
        ('train_final', 'final', limites['inicio'], limites['fin_train']),
        ('test', 'final', limites['inicio_test'], limites['fin']),
    ]
    resumen = []
    for segmento, version, inicio, fin in segmentos:
        ventanas = construir_ventanas(versiones[version], inicio, fin)
        np.savez_compressed(destino / f'ventanas_{segmento}.npz', **ventanas)
        resumen.append(dict(segmento=segmento, ventanas=len(ventanas['y']),
            primera_emision=str(ventanas['fecha_emision'][0]),
            ultima_emision=str(ventanas['fecha_emision'][-1]),
            objetivos_observados=int(ventanas['mascara_y'].sum()),
            objetivos_ausentes=int((~ventanas['mascara_y']).sum()),
            entradas_hist_ausentes=int((~ventanas['mascara_X_hist']).sum())))
    resumen = pd.DataFrame(resumen)
    resumen.to_csv(destino / 'resumen_ventanas.csv', index=False)
    assert antes == huellas_entrada(root), 'Una entrada original fue modificada'
    config = dict(k_elegido=k, candidatos_k=list(KS), semilla=SEMILLA,
        historial_dias=HISTORIAL, horizonte_dias=HORIZONTE,
        emision='cierre de D; precios hasta D-1; objetivos D+1 a D+90',
        disponibilidad='supuesto provisional; horarios de publicación no verificados',
        limites=limites, escalado=False, clima=False, modelos_entrenados=False,
        distancia='sqrt(3 / componentes_comunes * suma_diferencias_cuadradas)',
        desempate_vecinos='fecha ascendente', ponderacion='uniforme',
        seleccion='macro-MAE regional; 10% observado ocultado por región en validación',
        donantes='originales, anteriores a consulta; congelados al corte correspondiente',
        ventanas='origen móvil diario; sin actualización de donantes en validación/test',
        formato='NPZ sin objetos; float32; NaN conservados; máscaras booleanas',
        versiones={n: importlib.metadata.version(n) for n in
                   ['numpy', 'pandas', 'holidays', 'nbformat', 'nbclient']},
        huellas_entradas=antes)
    (destino / 'configuracion.json').write_text(json.dumps(config, indent=2, ensure_ascii=False) + '\n')
    informe = generar_informe(config, errores, cobertura, resumen)
    (root / 'reports/informe_knn_90d.md').write_text(informe)
    return dict(configuracion=config, seleccion=errores, cobertura=cobertura, ventanas=resumen)


def tabla_md(df):
    columnas = list(df.columns)
    return '\n'.join(['| ' + ' | '.join(columnas) + ' |',
                      '| ' + ' | '.join(['---'] * len(columnas)) + ' |']
                     + ['| ' + ' | '.join(str(v) for v in fila) + ' |'
                        for fila in df.round(6).itertuples(index=False, name=None)])


def generar_informe(config, errores, cobertura, resumen):
    return f'''# KNN temporal y entradas diarias a 90 días

## Alcance y decisiones

Preprocesamiento ejecutado, sin Min–Max, meteorología ni entrenamiento de modelos.
Se conserva el corte original 80/20: train hasta 2024-06-18 y test desde 2024-06-19.
Validación interna desde 2022-08-01; entrenamiento interno hasta 2022-07-31.
Emisión al cierre de D, precios hasta D−1 y objetivos D+1 a D+90.
La publicación hasta D−1 es un supuesto pendiente de comprobación.

## Reconstrucción de valores conocidos y selección de k

Se oculta floor(10% de observaciones) por región en validación, con semilla {SEMILLA}.
Los vecinos proceden exclusivamente del entrenamiento interno y de valores originales.
El k seleccionado es **{config['k_elegido']}**, según macro-MAE regional, sin usar test.
Este error mide reconstrucción de precios externos ocultados, no predicción del precio futuro
de Lima; tampoco garantiza que los faltantes reales tengan el mismo error.

{tabla_md(errores)}

KNN usa los otros tres precios disponibles como coordenadas y distancia nan-euclídea:
sqrt(3/m × suma de diferencias al cuadrado), con m componentes comunes. Todos están en S/kg.
No se aplica escalado; diferencias de dispersión entre mercados pueden influir en vecinos.
Los empates se resuelven por fecha ascendente y se promedian hasta k vecinos disponibles.
Sin componentes comunes o sin donantes, el precio sigue ausente. No se imputan objetivos Lima.

## Cobertura en calendario diario regular

{tabla_md(cobertura)}

Esta cobertura usa días calendario; difiere de la auditoría anterior sobre fechas observadas
de Lima. Se preservan cotizaciones regionales auditadas incluso en días sin registro Lima.
Ausencia original, observación e imputación quedan identificadas por separado.
Se mantienen los 28 días sin registro Lima, sin fabricar precios objetivo.

## Ventanas y formatos

{tabla_md(resumen)}

Historial: 180 días terminados en D−1. Calendario futuro: D+1 a D+90.
Los 90 objetivos quedan íntegramente dentro de cada segmento; ventanas que cruzan cortes
se descartan. Los conteos de objetivos incluyen repeticiones entre ventanas superpuestas.
Desarrollo usa donantes congelados en train interno; final usa donantes de todo train.
Las imputaciones de filas de train siempre usan solo donantes anteriores a la propia fila.
No actualizar donantes en test no impide usar nuevas observaciones históricas anteriores
a cada origen: esta es una evaluación de origen móvil, no un pronóstico fijo desde 2024.

Cada NPZ incluye X_hist, X_futuro, y, mascara_y, mascara_X_hist, X_tabular, fechas de emisión,
fechas objetivo y nombres de columnas. X_tabular concatena el historial aplanado y calendario
futuro; conserva NaN. Los modelos aún deberán adaptar máscaras y pérdidas: las redes no
pueden consumir directamente NaN y los objetivos ausentes deben excluirse de las métricas.
Las marcas históricas de observación, ausencia e imputación son también columnas de entrada.
No hay precios futuros de regiones entre las entradas.

## Evidencia y pendientes

Salidas: data/processed/knn_90d; auditoria_vecinos.csv conserva fechas de cada donante.
configuracion.json registra decisiones y SHA-256 de entradas; los originales no se modifican.
Las pruebas verifican causalidad de vecinos, invariancia ante cambios en test, casos sin
vecinos, conservación de observaciones y fronteras/fechas de ventanas.
Pendientes: verificar horarios de publicación, resolver incidencias documentales de precios,
escalado si corresponde, adaptar las entradas a cada modelo, entrenar y evaluar pronósticos.
El dato Junín de 2024-04-03 conserva 0.01 S/kg; KNN no resuelve ese incidente documental.
'''


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    resultado = ejecutar()
    print('k seleccionado:', resultado['configuracion']['k_elegido'])
    print(resultado['ventanas'].to_string(index=False))
