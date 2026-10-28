# NBEATSx: primeros resultados con siete días

## Diseño ejecutado

Implementación oficial neuralforecast 3.3.0, PyTorch CPU.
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

Tres folds expansivos iguales a los anteriores y tres semillas por grupo: (20261028, 20261029, 20261030).
Arquitectura pequeña, stacks identity/exogenous, bloques [2,1], MLP [64,64] por stack,
ReLU, dropout 0.1. Adam lr=.001, weight decay=.0001, batch 128, gradiente máximo 1.
Pérdida MAE en S/kg enmascarada. Hasta 600 actualizaciones (no épocas),
validación cada 25 y paciencia 6 verificaciones.
Se conserva el checkpoint de menor MAE por semilla/fold. No se busca la mejor semilla.
No se copiaron los 30 stacks/512 neuronas/500 épocas del artículo como configuración ganadora.

## Resultados de selección

| grupo | MAE_cv | RMSE_cv | MASE_cv | entrenamientos | parametros | std_entre_semillas |
| --- | --- | --- | --- | --- | --- | --- |
| A | 0.081808 | 0.115459 | 0.907631 | 9 | 41830 | 0.000126 |
| B | 0.080987 | 0.113976 | 0.898158 | 9 | 57958 | 0.000383 |

MAE/RMSE en S/kg. MASE utiliza el denominador estacional observado de siete días
del entrenamiento de cada fold. std_entre_semillas es la dispersión de tres promedios
temporales; no un intervalo de confianza. Cada grupo comprende nueve entrenamientos.

| modelo | MAE_cv |
| --- | --- |
| persistencia | 0.082411 |
| XGBoost_A_historial7 | 0.097791 |
| NBEATSx_A | 0.081808 |
| NBEATSx_B | 0.080987 |

NBEATSx muestra media de errores de tres semillas y tres folds; XGBoost usa su semilla
fija anterior y persistencia no requiere entrenamiento. Las fechas, objetivos, máscaras
y pesos de los folds son los mismos. Las arquitecturas y presupuestos computacionales
no son iguales: esta es una primera comparación, no una búsqueda exhaustiva equiparada.
Las métricas del ensamble de tres predicciones se guardan aparte; no se confunden
con promediar errores individuales. El grupo seleccionado es B.

![Comparación en validación](comparacion.png)

## Artefactos y límites

Modelos/predicciones por fold y semilla, curvas, auditorías KNN, configuraciones,
tiempos y seis modelos finales reajustados con todo train. Pasos finales por grupo:
{'A': 225, 'B': 50}, mediana de los nueve checkpoints de validación.
Los checkpoints finales se recargan y verifican contra las predicciones originales.

**No se volvió a evaluar test.** Su periodo ya había sido examinado; el historial de siete
días se eligió previamente en estos mismos folds y los resultados son de selección exploratoria,
no evidencia independiente de mejora ni garantía de rendimiento futuro. Los objetivos se
repiten en ventanas superpuestas. Se conservan por hashes los resultados previos.
Clima y GRU siguen pendientes. No se produjo un pronóstico actualizado ni recomendaciones económicas.

Fuente técnica: [NBEATSx oficial](https://nixtlaverse.nixtla.io/neuralforecast/models.nbeatsx.html)
y [código de la arquitectura](https://github.com/Nixtla/neuralforecast/blob/main/neuralforecast/models/nbeatsx.py).
