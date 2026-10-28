# XGBoost: pronóstico diario hasta 90 días

## Diseño ejecutado

Solo XGBoost, sin Min–Max, clima, GRU ni NBEATSx. Referencia sin aprendizaje: persistencia
del último precio Lima observado. Emisión al cierre de D; precios hasta D−1; objetivos D+1 a D+90.
La disponibilidad de publicaciones sigue siendo provisional. El test es de origen móvil:
el historial avanza, pero ni los modelos ni los donantes KNN se actualizan durante prueba.

Un modelo directo por grupo aprende f(historial, horizonte, calendario objetivo).
Produce 90 valores sin alimentar predicciones previas ni usar precios externos futuros.
Se reutilizan las ventanas de 180 días. Para limitar dimensionalidad y costo, los 3600 campos
aplanados se resumen con rezagos (1, 2, 3, 7, 14, 30, 60, 90, 180), media/desviación/fracción disponible y observada
en ventanas (7, 30, 90, 180), fracción imputada regional y calendario. A contiene Lima/calendario;
B añade regiones y sus indicadores. Ambos usan mismas fechas y objetivos observados.
Los NaN de entrada se conservan para el manejo nativo de XGBoost; las etiquetas ausentes
se excluyen. Los 90 objetivos deben quedar dentro de su segmento.

## Selección y configuración congelada

Máximo 800 árboles, profundidades candidatas 3 y 5; hist, aprendizaje 0.05, subsample y
colsample 0.8, max_bin 128, lambda 1, semilla 20261028, seis hilos CPU.
Objetivo de entrenamiento: error cuadrático; selección/parada por MAE de validación,
paciencia 40. El refit final usa todo train y exactamente los árboles elegidos, sin eval_set test.
La tabla del artículo orienta el límite de 800 árboles/profundidad 5; no se copia como ganador.

| grupo | max_depth | max_arboles | arboles_elegidos | mae_validacion | segundos | caracteristicas | etiquetas_train | etiquetas_validacion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 3 | 800 | 44 | 0.327988 | 0.524939 | 34 | 222722 | 53730 |
| A | 5 | 800 | 26 | 0.339118 | 0.453348 | 34 | 222722 | 53730 |
| B | 3 | 800 | 70 | 0.335473 | 2.196709 | 121 | 222722 | 53730 |
| B | 5 | 800 | 59 | 0.359292 | 2.232136 | 121 | 222722 | 53730 |

configuracion_congelada.json se guarda antes de evaluar test, con versiones, hashes y selección.
KNN y XGBoost comparten validación; su error es de selección y no es una evaluación independiente.
No se cambiaron candidatos después de consultar test.

## Resultados

| segmento | modelo | horizonte | n | MAE | RMSE | MASE |
| --- | --- | --- | --- | --- | --- | --- |
| validacion | persistencia | todos | 53730 | 0.237391 | 0.319654 | 2.689229 |
| validacion | XGBoost_A | todos | 53730 | 0.327988 | 0.447507 | 3.715548 |
| validacion | XGBoost_B | todos | 53730 | 0.335473 | 0.457661 | 3.800335 |
| test | persistencia | todos | 69210 | 0.301873 | 0.407297 | 3.333608 |
| test | XGBoost_A | todos | 69210 | 0.269836 | 0.366324 | 2.979821 |
| test | XGBoost_B | todos | 69210 | 0.29137 | 0.392163 | 3.217614 |

MAE/RMSE en S/kg. MASE divide el MAE por el error ingenuo estacional de siete días,
calculado con pares observados del entrenamiento correspondiente en calendario regular.
Denominadores: validación 0.088275; test 0.090555 S/kg.
El promedio agrega pares origen–horizonte; hay objetivos repetidos entre ventanas superpuestas.
No son observaciones independientes ni intervalos de confianza.

| segmento | modelo | horizonte | n | MAE | RMSE | MASE |
| --- | --- | --- | --- | --- | --- | --- |
| test | persistencia | 7 | 769 | 0.11948 | 0.159586 | 1.319424 |
| test | persistencia | 30 | 769 | 0.247165 | 0.312573 | 2.729461 |
| test | persistencia | 60 | 769 | 0.368765 | 0.471068 | 4.072291 |
| test | persistencia | 90 | 769 | 0.471925 | 0.58577 | 5.211493 |
| test | XGBoost_A | 7 | 769 | 0.169452 | 0.23807 | 1.871271 |
| test | XGBoost_A | 30 | 769 | 0.223188 | 0.299693 | 2.464684 |
| test | XGBoost_A | 60 | 769 | 0.307847 | 0.40509 | 3.399574 |
| test | XGBoost_A | 90 | 769 | 0.39283 | 0.495649 | 4.33805 |
| test | XGBoost_B | 7 | 769 | 0.186282 | 0.254952 | 2.057121 |
| test | XGBoost_B | 30 | 769 | 0.243043 | 0.321223 | 2.68394 |
| test | XGBoost_B | 60 | 769 | 0.335683 | 0.437789 | 3.706971 |
| test | XGBoost_B | 90 | 769 | 0.413096 | 0.525949 | 4.56185 |

Reducción relativa de MAE de B frente a A en test: **-7.98%**.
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
