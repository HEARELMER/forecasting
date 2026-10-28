# KNN temporal y entradas diarias a 90 días

## Alcance y decisiones

Preprocesamiento ejecutado, sin Min–Max, meteorología ni entrenamiento de modelos.
Se conserva el corte original 80/20: train hasta 2024-06-18 y test desde 2024-06-19.
Validación interna desde 2022-08-01; entrenamiento interno hasta 2022-07-31.
Emisión al cierre de D, precios hasta D−1 y objetivos D+1 a D+90.
La publicación hasta D−1 es un supuesto pendiente de comprobación.

## Reconstrucción de valores conocidos y selección de k

Se oculta floor(10% de observaciones) por región en validación, con semilla 20261028.
Los vecinos proceden exclusivamente del entrenamiento interno y de valores originales.
El k seleccionado es **10**, según macro-MAE regional, sin usar test.
Este error mide reconstrucción de precios externos ocultados, no predicción del precio futuro
de Lima; tampoco garantiza que los faltantes reales tengan el mismo error.

| k | region | ocultados | reconstruidos | mae |
| --- | --- | --- | --- | --- |
| 3 | ayacucho | 18 | 18 | 0.332963 |
| 3 | junin | 22 | 22 | 0.320694 |
| 3 | huanuco | 25 | 25 | 0.1736 |
| 5 | ayacucho | 18 | 18 | 0.317667 |
| 5 | junin | 22 | 22 | 0.304166 |
| 5 | huanuco | 25 | 25 | 0.17848 |
| 10 | ayacucho | 18 | 18 | 0.293889 |
| 10 | junin | 22 | 22 | 0.274848 |
| 10 | huanuco | 25 | 25 | 0.17112 |

KNN usa los otros tres precios disponibles como coordenadas y distancia nan-euclídea:
sqrt(3/m × suma de diferencias al cuadrado), con m componentes comunes. Todos están en S/kg.
No se aplica escalado; diferencias de dispersión entre mercados pueden influir en vecinos.
Los empates se resuelven por fecha ascendente y se promedian hasta k vecinos disponibles.
Sin componentes comunes o sin donantes, el precio sigue ausente. No se imputan objetivos Lima.

## Cobertura en calendario diario regular

| version | segmento | region | dias | observados | cobertura_original_pct | imputados | faltantes_restantes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| desarrollo | train_interno | ayacucho | 2768 | 915 | 33.056358 | 1833 | 20 |
| desarrollo | train_interno | junin | 2768 | 929 | 33.562139 | 1819 | 20 |
| desarrollo | train_interno | huanuco | 2768 | 1107 | 39.992775 | 1641 | 20 |
| desarrollo | validacion | ayacucho | 688 | 184 | 26.744186 | 503 | 1 |
| desarrollo | validacion | junin | 688 | 224 | 32.55814 | 463 | 1 |
| desarrollo | validacion | huanuco | 688 | 254 | 36.918605 | 433 | 1 |
| final | train_final | ayacucho | 3456 | 1099 | 31.799769 | 2336 | 21 |
| final | train_final | junin | 3456 | 1153 | 33.362269 | 2282 | 21 |
| final | train_final | huanuco | 3456 | 1361 | 39.380787 | 2074 | 21 |
| final | test | ayacucho | 858 | 168 | 19.58042 | 690 | 0 |
| final | test | junin | 858 | 249 | 29.020979 | 609 | 0 |
| final | test | huanuco | 858 | 317 | 36.946387 | 541 | 0 |

Esta cobertura usa días calendario; difiere de la auditoría anterior sobre fechas observadas
de Lima. Se preservan cotizaciones regionales auditadas incluso en días sin registro Lima.
Ausencia original, observación e imputación quedan identificadas por separado.
Se mantienen los 28 días sin registro Lima, sin fabricar precios objetivo.

## Ventanas y formatos

| segmento | ventanas | primera_emision | ultima_emision | objetivos_observados | objetivos_ausentes | entradas_hist_ausentes |
| --- | --- | --- | --- | --- | --- | --- |
| train_interno | 2498 | 2015-07-01 | 2022-05-02 | 222722 | 2098 | 13286 |
| validacion | 599 | 2022-07-31 | 2024-03-20 | 53730 | 180 | 900 |
| train_final | 3186 | 2015-07-01 | 2024-03-20 | 284462 | 2278 | 14186 |
| test | 769 | 2024-06-18 | 2026-07-26 | 69210 | 0 | 0 |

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
