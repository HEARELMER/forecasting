# XGBoost diario: próximos siete días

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

| variante | normalizado | max_depth | mae_medio | mae_std | folds | arboles_mediana |
| --- | --- | --- | --- | --- | --- | --- |
| A | False | 3 | 0.101139 | 0.056361 | 3 | 70.0 |
| A | False | 5 | 0.10431 | 0.062173 | 3 | 50.0 |
| B_minmax | True | 3 | 0.102571 | 0.057118 | 3 | 85.0 |
| B_minmax | True | 5 | 0.110048 | 0.061736 | 3 | 39.0 |
| B_sin_escalado | False | 3 | 0.100761 | 0.051206 | 3 | 90.0 |
| B_sin_escalado | False | 5 | 0.110691 | 0.060038 | 3 | 45.0 |

Selección por media de MAE de los tres folds (igual peso); empates: sin escalado y menor
profundidad. Árboles finales: mediana entera inferior de las tres cantidades elegidas por parada temprana.
Configuración congelada antes del nuevo test: **{"A": {"variante": "A", "normalizado": false, "max_depth": 3, "n_estimators": 70}, "B": {"variante": "B_sin_escalado", "normalizado": false, "max_depth": 3, "n_estimators": 90}}**.
El máximo sigue siendo 800 árboles, learning rate .05, hist, seis hilos y paciencia 40.

Reconstrucción auxiliar de datos regionales: 10% observado ocultado por región/fold,
misma máscara en ambas variantes y semilla fija. Tabla: media de MAE por fold en S/kg.
Esta reconstrucción no es la métrica usada para seleccionar el pronóstico de Lima.

| normalizado | region | mae |
| --- | --- | --- |
| False | ayacucho | 0.389048 |
| False | huanuco | 0.125147 |
| False | junin | 0.186576 |
| True | ayacucho | 0.386165 |
| True | huanuco | 0.123577 |
| True | junin | 0.184088 |

## Prueba exploratoria

| segmento | modelo | horizonte | n | MAE | RMSE | MASE |
| --- | --- | --- | --- | --- | --- | --- |
| test | persistencia | todos | 5964 | 0.095828 | 0.139207 | 1.058238 |
| test | ingenuo_semanal | todos | 5964 | 0.124735 | 0.175843 | 1.377457 |
| test | XGBoost_A | todos | 5964 | 0.108992 | 0.154383 | 1.203609 |
| test | XGBoost_B | todos | 5964 | 0.114118 | 0.160999 | 1.260211 |

| segmento | modelo | horizonte | n | MAE | RMSE | MASE |
| --- | --- | --- | --- | --- | --- | --- |
| test | persistencia | 7 | 852 | 0.127254 | 0.177609 | 1.405269 |
| test | ingenuo_semanal | 7 | 852 | 0.172148 | 0.229205 | 1.90104 |
| test | XGBoost_A | 7 | 852 | 0.135038 | 0.184028 | 1.491229 |
| test | XGBoost_B | 7 | 852 | 0.136599 | 0.18543 | 1.508466 |

MAE/RMSE en S/kg; MASE usa denominador estacional observado de siete días en train:
0.090555 S/kg. Se agregan pares origen–horizonte; los objetivos se repiten entre ventanas.
Referencia persistencia: último precio observado. Ingenuo semanal: último precio del mismo
día de semana anterior a D; si falta se busca otra semana anterior y luego persistencia.
Test utiliza 852 orígenes y train 3269; no se reentrenan modelos ni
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
