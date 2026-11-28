# Informe de modelado: precio diario de papa Canchán en Lima

Documento de trabajo para redactar el artículo. Sigue la organización de *Study methodology* de Nayak et al. (2024) y describe lo que **se ejecutó**, con los resultados tal como salieron. Las cifras provienen de `reports/resultados/` y `reports/resultados/experimentos/`; los comandos para reproducirlas están al final.

## 1. Resumen

- **Pregunta.** ¿Los precios de Ayacucho, Junín y Huánuco y el clima de sus zonas productoras mejoran el pronóstico del precio mayorista diario de Canchán en Lima frente a su propio historial y calendario?
- **Respuesta con los datos actuales.** No de forma demostrable. Los modelos con variables regionales o climáticas quedan, en el mejor caso, un 1–2 % por debajo del error de la **persistencia** (repetir el último precio) en el tramo final, y ninguna mejora es estadísticamente significativa al 5 % (Diebold-Mariano). NBEATSx con esas variables incluso empeora en ese tramo.
- **Cambio con la mejora más consistente.** Entrenar **un XGBoost por día del horizonte** (XGBoost dedicado) queda por debajo de la persistencia en validación y retrospectiva. Reduce el MAE un 1–3 % entre D+3 y D+7 y hasta un 2.3 % a 30 días con 56 días de historia. La dirección es consistente (30 de 30 comparaciones de D+3 a D+7), pero el tamaño es pequeño y sin significancia estadística.
- **Hallazgos metodológicos útiles para el artículo.** La imputación KNN reconstruye los precios regionales con 2 a 4 veces más error que repetir el último valor observado; el 61–71 % de los días regionales no tiene dato; hay valores atípicos puntuales (incluida una unidad errónea de 0.01 S/kg en Junín); y las métricas del artículo semilla están cerca de la persistencia (MASE ≈ 1).

## 2. Datos (recolección)

| Elemento | Detalle |
|---|---|
| Objetivo | Precio promedio diario mayorista de Canchán en Lima, S/kg (unidad confirmada por el usuario). |
| Periodo | 2015-01-02 a 2026-10-24 (4314 días de calendario; 4286 con precio Lima). |
| Precios regionales | Ayacucho 1267 días con dato (29 %), Junín 1402 (33 %), Huánuco 1678 (39 %). Fuentes en `data/raw`; la preparación está auditada en `reports/informe_preparacion_canchan.md`. |
| Clima | NASA POWER, `PRECTOTCORR`, `T2M`, `T2M_MAX`, `T2M_MIN`, 2015-01-01 a 2026-10-24, 30 distritos preseleccionados, 10 celdas de grilla (Ayacucho 2, Huánuco 2, Junín 6), sin faltantes. |
| Calendario | día de la semana, mes, día del año, feriados nacionales (`data/interim/feriados_peru.csv`). |

**Advertencias que deben aparecer en el artículo**

1. La selección de zonas productoras 2025 figura como `DIAGNOSTICO_COMPLETO_SELECCION_PENDIENTE` (0 zonas seleccionadas formalmente; pendientes de documentación en `reports/zonas_productoras_2025/resumen.json`). El clima se calculó para 30 distritos **preseleccionados**; no debe presentarse como una selección definitiva.
2. El nombre exacto de la fuente de precios y el establecimiento de Lima no constan en los reportes auditados; verificar antes de afirmarlos (ver `CONTEXT.md`).
3. La cobertura regional es baja: en promedio los modelos ven un precio regional real solo 1 de cada 3 días.

### Escenarios de variables

| Escenario | Variables |
|---|---|
| A | Historial de Lima + calendario |
| B | A + precios regionales (nivel, observado/imputado, días desde la última observación) |
| C | B + precipitación y temperatura (media, máxima, mínima) |
| Cp | B + solo precipitación |
| Ct | B + solo temperatura |

## 3. Preprocesamiento

**3.1 Diseño de ventanas.** Entrada: 14 días (D−14 … D−1). Salida: 7 precios de Lima (D … D+6). Del futuro solo se conoce el calendario. Se exige un contexto mínimo de 180 días.

**3.2 Partición temporal.**

| Conjunto | Entrenamiento hasta | Evaluación |
|---|---|---|
| fold 1 | 2022-07-31 | hasta 2023-03-31 |
| fold 2 | 2023-03-31 | hasta 2023-11-30 |
| fold 3 | 2023-11-30 | hasta 2024-06-18 |
| **Retrospectiva** | 2024-06-18 | 2024-06-19 a 2026-10-24 (858 días) |

La retrospectiva **no es un test independiente**: fue consultada varias veces durante el desarrollo. En ella el número de pasos (NBEATSx) o de árboles (XGBoost) se fija con la mediana de los tres folds.

**3.3 Valores atípicos.** Regla causal (`limpiar_atipicos` en `src/datos_modelado.py`): un precio regional pasa a faltante si **a la vez** (a) su razón con el precio de Lima del mismo día se aleja más de 4 desviaciones robustas (MAD) de la mediana de entrenamiento y (b) difiere más de 35 % de la mediana de las últimas 5 observaciones aceptadas. Los datos originales no se modifican. Marca 11 puntos:

| Región | Fechas (valor, S/kg) |
|---|---|
| Ayacucho | 2020-11-06 (0.87), 2022-12-21 y 2022-12-28 (6.00), 2023-01-09 y 2023-01-23 (4.50), 2025-01-06 (1.50), 2026-03-30 (3.50) |
| Junín | 2023-10-30 (2.50), 2024-02-28 (1.50), 2024-03-01 (2.00), **2024-04-03 (0.01; conversión de «saco 100 kg», los vecinos valen 1.00)** |
| Huánuco | ninguno |

Limitación: el criterio no garantiza que no queden atípicos. Una verificación independiente (Hampel centrado) todavía señala casos discutibles que son probablemente reales (Ayacucho 2020-06 con 0.30, cuando Lima también bajó a 0.57; la subida persistente de Junín en 2024-12).

**3.4 Imputación de precios regionales.** Se comparó con una prueba de enmascarado: se esconde el 15 % de los precios regionales observados (2018 hasta el corte) y se reconstruyen. MAE en S/kg:

| metodo | ayacucho | huanuco | junin |
|---|---|---|---|
| Interpolación lineal (usa el futuro) | 0.0654 | 0.0378 | 0.0589 |
| KNN (k=10) | 0.1900 | 0.1139 | 0.1957 |
| Kalman, filtro causal | 0.0949 | 0.0485 | 0.0756 |
| Último valor observado | 0.0959 | 0.0485 | 0.0721 |

El **último valor observado** (causal) iguala al filtro de Kalman causal y supera ampliamente a KNN. Se adoptó como imputación principal, con la variable «días desde la última observación». La interpolación lineal usa el futuro y se muestra solo como cota. Lima no se imputa.

**3.5 Normalización.** XGBoost no escala y predice el **cambio frente al último precio de Lima** (`reg:absoluteerror`). NBEATSx normaliza Lima y regiones con la media y desviación de Lima dentro de cada ventana; el clima se estandariza con media y desviación hasta el corte.

## 4. Construcción de los modelos

| Modelo | Configuración principal |
|---|---|
| Persistencia | Repite el último precio conocido en los 7 días. Es la referencia. |
| ARIMAX | (1,0,0)(1,0,0,7), exógenas con rezago 8, reestimación cada 180 días, `maxiter` 300. |
| XGBoost (compartido) | Un modelo por escenario para los 7 pasos (el paso es una variable). Profundidad 3, tasa 0.05, hasta 800 árboles con parada temprana de 30, submuestreo 0.8, columnas 0.8. |
| **XGBoost dedicado** | Mismos hiperparámetros, **un modelo por día del horizonte** (D+1 … D+7). Código en `src/modelo_xgboost_dedicado.py`, notebook 08. |
| NBEATSx | NeuralForecast, pilas *identity* + *exogenous*, bloques [2, 1], MLP 64×64, dropout 0.1, pérdida MAE, Adam (tasa 1e-3, decaimiento 1e-4), lote 128, hasta 600 pasos con validación cada 25 y paciencia 6, recorte de gradiente 1. |

Todos los modelos con aleatoriedad usan 3 semillas (20261028, 20261029, 20261030). Una GRU se probó y se descartó (ver 6.3).

## 5. Evaluación

- **Métricas:** MAE, RMSE, sMAPE, MASE y QL (pinball 0.5 = MAE/2), como en el artículo semilla. El MASE escala con el error ingenuo de rezago 7 hasta el corte de cada periodo.
- **Validación:** promedio de los tres folds (y las semillas). **Retrospectiva:** tramo final.
- **Significancia:** test de Diebold-Mariano con varianza HAC (rezago = paso) y corrección de Harvey, sobre el error absoluto por origen, frente a la persistencia (`dm_test` en `src/experimentos.py`).
- Los resultados por semilla se promedian; las tablas de la sección 7.2 en cambio ensamblan (promedian) las 3 semillas antes de medir el error, por lo que difieren en el cuarto decimal de la tabla principal.

## 6. Resultados

### 6.1 Resultado principal (horizonte de 7 días, pipeline final)

Pipeline final: imputación con último valor observado + limpieza de atípicos. MAE, RMSE y MASE en S/kg (menor es mejor). Persistencia: MAE 0.0731 en validación y 0.0830 en retrospectiva (ver su fila para las demás métricas).

| modelo | grupo | MAE valid. | MAE retr. | RMSE valid. | RMSE retr. | MASE valid. | MASE retr. |
|---|---|---|---|---|---|---|---|
| Persistencia | ref | 0.0731 | 0.0830 | 0.1062 | 0.1243 | 0.8103 | 0.9166 |
| ARIMAX | A | 0.0735 | 0.0832 | 0.1055 | 0.1239 | 0.8147 | 0.9189 |
| ARIMAX | B | 0.0744 | 0.0831 | 0.1058 | 0.1237 | 0.8250 | 0.9175 |
| ARIMAX | C | 0.0763 | 0.0840 | 0.1066 | 0.1244 | 0.8464 | 0.9271 |
| ARIMAX | Cp | 0.0750 | 0.0834 | 0.1061 | 0.1240 | 0.8327 | 0.9206 |
| ARIMAX | Ct | 0.0747 | 0.0830 | 0.1056 | 0.1234 | 0.8286 | 0.9169 |
| XGBoost | A | 0.0729 | 0.0829 | 0.1054 | 0.1233 | 0.8081 | 0.9150 |
| XGBoost | B | 0.0732 | 0.0828 | 0.1054 | 0.1237 | 0.8118 | 0.9149 |
| XGBoost | C | 0.0724 | 0.0829 | 0.1038 | 0.1237 | 0.8036 | 0.9150 |
| XGBoost | Cp | 0.0724 | 0.0828 | 0.1045 | 0.1236 | 0.8029 | 0.9149 |
| XGBoost | Ct | 0.0727 | 0.0829 | 0.1040 | 0.1240 | 0.8061 | 0.9157 |
| XGBoost dedicado | A | 0.0725 | 0.0824 | 0.1048 | 0.1226 | 0.8043 | 0.9098 |
| XGBoost dedicado | B | 0.0721 | 0.0829 | 0.1042 | 0.1228 | 0.7996 | 0.9150 |
| XGBoost dedicado | C | 0.0719 | 0.0822 | 0.1037 | 0.1217 | 0.7971 | 0.9075 |
| XGBoost dedicado | Cp | 0.0715 | 0.0830 | 0.1034 | 0.1228 | 0.7928 | 0.9163 |
| XGBoost dedicado | Ct | 0.0720 | 0.0820 | 0.1038 | 0.1216 | 0.7985 | 0.9053 |
| NBEATSx | A | 0.0720 | 0.0832 | 0.1035 | 0.1240 | 0.7989 | 0.9190 |
| NBEATSx | B | 0.0724 | 0.0868 | 0.1035 | 0.1281 | 0.8033 | 0.9590 |
| NBEATSx | C | 0.0735 | 0.0858 | 0.1032 | 0.1256 | 0.8143 | 0.9473 |
| NBEATSx | Cp | 0.0725 | 0.0862 | 0.1037 | 0.1271 | 0.8038 | 0.9521 |
| NBEATSx | Ct | 0.0723 | 0.0866 | 0.1014 | 0.1262 | 0.8020 | 0.9560 |

Lectura:
- Con solo Lima (A), todos los modelos quedan al nivel de la persistencia.
- Agregar regiones y clima **no mejora** y, en NBEATSx, **empeora** en la retrospectiva (hasta +4.6 % de MAE).
- Margen de MAE frente a la persistencia (positivo = mejor). XGBoost compartido: retrospectiva +0.1 % a +0.2 %; validación −0.2 % (escenario B) a +1.0 %. **XGBoost dedicado**: retrospectiva +0.04 % a +1.2 %; validación +0.8 % a +2.2 %, sin escenarios por encima de la persistencia.

### 6.2 Error por día del horizonte

MAE por día, validación:

| modelo | grupo | D+1 | D+2 | D+3 | D+4 | D+5 | D+6 | D+7 |
|---|---|---|---|---|---|---|---|---|
| Persistencia | ref | 0.0386 | 0.0559 | 0.0667 | 0.0761 | 0.0839 | 0.0918 | 0.0985 |
| XGBoost | A | 0.0390 | 0.0560 | 0.0666 | 0.0758 | 0.0836 | 0.0913 | 0.0978 |
| XGBoost dedicado | A | 0.0386 | 0.0558 | 0.0665 | 0.0757 | 0.0831 | 0.0909 | 0.0970 |
| XGBoost dedicado | Ct | 0.0386 | 0.0558 | 0.0664 | 0.0751 | 0.0825 | 0.0902 | 0.0953 |
| NBEATSx | A | 0.0395 | 0.0560 | 0.0659 | 0.0746 | 0.0819 | 0.0896 | 0.0966 |
| NBEATSx | Ct | 0.0415 | 0.0570 | 0.0663 | 0.0746 | 0.0817 | 0.0895 | 0.0957 |

MAE por día, retrospectiva:

| modelo | grupo | D+1 | D+2 | D+3 | D+4 | D+5 | D+6 | D+7 |
|---|---|---|---|---|---|---|---|---|
| Persistencia | ref | 0.0372 | 0.0598 | 0.0743 | 0.0867 | 0.0983 | 0.1079 | 0.1169 |
| XGBoost | A | 0.0386 | 0.0602 | 0.0742 | 0.0860 | 0.0976 | 0.1072 | 0.1163 |
| XGBoost dedicado | A | 0.0373 | 0.0598 | 0.0741 | 0.0861 | 0.0971 | 0.1068 | 0.1156 |
| XGBoost dedicado | Ct | 0.0373 | 0.0596 | 0.0732 | 0.0854 | 0.0967 | 0.1061 | 0.1154 |
| NBEATSx | A | 0.0378 | 0.0602 | 0.0746 | 0.0866 | 0.0982 | 0.1078 | 0.1173 |
| NBEATSx | Ct | 0.0411 | 0.0619 | 0.0766 | 0.0898 | 0.1018 | 0.1126 | 0.1221 |

A un día ningún modelo supera a la persistencia. La ventaja aparece a partir de D+3 y crece con el horizonte.

### 6.3 Efecto del XGBoost dedicado y significancia

Mejora porcentual frente a la persistencia y valor p de Diebold-Mariano, por día (horizonte 7, historial 14):

| grupo | dia | mejora % valid. | p valid. | mejora % retro. | p retro. |
|---|---|---|---|---|---|
| A | 1 | -0.130 | 0.001 | -0.233 | 0.000 |
| A | 2 | 0.219 | 0.209 | -0.045 | 0.700 |
| A | 3 | 0.306 | 0.289 | 0.309 | 0.775 |
| A | 4 | 0.511 | 0.250 | 0.715 | 0.707 |
| A | 5 | 0.863 | 0.127 | 1.198 | 0.335 |
| A | 6 | 0.926 | 0.197 | 1.050 | 0.582 |
| A | 7 | 1.464 | 0.144 | 1.174 | 0.541 |
| C | 1 | -0.186 | 0.000 | -0.183 | 0.000 |
| C | 2 | 0.101 | 0.585 | 0.027 | 0.858 |
| C | 3 | 0.795 | 0.198 | 1.247 | 0.202 |
| C | 4 | 1.215 | 0.146 | 1.582 | 0.360 |
| C | 5 | 2.163 | 0.124 | 1.213 | 0.602 |
| C | 6 | 2.052 | 0.154 | 1.867 | 0.422 |
| C | 7 | 3.348 | 0.092 | 0.513 | 0.846 |
| Ct | 1 | -0.160 | 0.000 | -0.158 | 0.000 |
| Ct | 2 | 0.192 | 0.430 | 0.216 | 0.611 |
| Ct | 3 | 0.566 | 0.240 | 1.570 | 0.091 |
| Ct | 4 | 1.286 | 0.150 | 1.460 | 0.086 |
| Ct | 5 | 1.667 | 0.213 | 1.551 | 0.260 |
| Ct | 6 | 1.797 | 0.199 | 1.615 | 0.498 |
| Ct | 7 | 3.052 | 0.105 | 1.381 | 0.577 |

- De D+3 a D+7 las **30 comparaciones** (3 escenarios × 5 horizontes × 2 fases) favorecen al modelo; no son independientes entre sí, así que esto no es una prueba estadística.
- **Ninguna mejora es significativa al 5 %** (los p van de 0.09 a 0.86). D+1 sale «significativo» solo porque el modelo es 0.0001 peor de forma casi constante.

### 6.3b Pruebas directas de H1 y H2 y comparaciones con la persistencia

Diferencia de MAE por origen (promedio de los siete días, tres semillas promediadas), intervalo de confianza del 95 % por *bootstrap* de bloques móviles (14 orígenes, 2 000 remuestreos), Diebold-Mariano con rezago 12 y corrección de Harvey. Tabla completa en `reports/resultados/experimentos/escenarios_diebold_mariano.csv`.

- **H1 (B−A):** de −0,0004 a +0,0034 S/kg. Ningún IC excluye el cero salvo NBEATSx en la retrospectiva, que **empeora** (+0,0034; IC 0,0005 a 0,0071; p = 0,084).
- **H2 (C−B):** de −0,0015 a +0,0020 S/kg. **2 de 32 comparaciones entre escenarios son significativas al 5 %**: XGBoost dedicado en la retrospectiva, C−B (−0,0007; IC −0,0012 a −0,0001; p = 0,032) y Ct−B (−0,0008; IC −0,0016 a −0,0001; p = 0,044), un 0,8 % y 1,0 % del error y tamaño del efecto pequeño (−0,14 y −0,15). No se repiten en validación (p = 0,38 y 0,62). Con 32 pruebas se esperan 1,6 positivos por azar y con la corrección de Holm el menor p ajustado es 0,99.
- **Contra la persistencia:** 0 de 40 comparaciones significativas (p ≥ 0,076).

Lectura: no hay evidencia sólida de que el clima mejore el pronóstico; los dos casos significativos se tratan como exploratorios.

### 6.4 Efecto del método de imputación en los modelos

MAE en **validación**:

| modelo | grupo | KNN (k=10), sin limpiar | Último valor observado + limpieza | Kalman, suavizado hasta el corte + filtro, con limpieza | Kalman, suavizado total (artículo semilla, con fuga), con limpieza |
|---|---|---|---|---|---|
| NBEATSx | A | 0.0720 | 0.0720 | 0.0720 | 0.0720 |
| NBEATSx | B | 0.0719 | 0.0724 | 0.0725 | 0.0726 |
| NBEATSx | C | 0.0719 | 0.0735 | 0.0738 | 0.0735 |
| NBEATSx | Cp | 0.0720 | 0.0725 | 0.0731 | 0.0728 |
| NBEATSx | Ct | 0.0710 | 0.0723 | 0.0732 | 0.0731 |
| XGBoost | A | 0.0729 | 0.0729 | 0.0729 | 0.0729 |
| XGBoost | B | 0.0725 | 0.0732 | 0.0726 | 0.0728 |
| XGBoost | C | 0.0729 | 0.0724 | 0.0720 | 0.0720 |
| XGBoost | Cp | 0.0726 | 0.0724 | 0.0721 | 0.0721 |
| XGBoost | Ct | 0.0730 | 0.0727 | 0.0722 | 0.0722 |

MAE en **retrospectiva**:

| modelo | grupo | KNN (k=10), sin limpiar | Último valor observado + limpieza | Kalman, suavizado hasta el corte + filtro, con limpieza | Kalman, suavizado total (artículo semilla, con fuga), con limpieza |
|---|---|---|---|---|---|
| NBEATSx | A | 0.0832 | 0.0832 | 0.0832 | 0.0832 |
| NBEATSx | B | 0.0847 | 0.0868 | 0.0883 | 0.0876 |
| NBEATSx | C | 0.0851 | 0.0858 | 0.0866 | 0.0858 |
| NBEATSx | Cp | 0.0843 | 0.0862 | 0.0872 | 0.0865 |
| NBEATSx | Ct | 0.0857 | 0.0866 | 0.0866 | 0.0859 |
| XGBoost | A | 0.0829 | 0.0829 | 0.0829 | 0.0829 |
| XGBoost | B | 0.0828 | 0.0828 | 0.0833 | 0.0828 |
| XGBoost | C | 0.0827 | 0.0829 | 0.0826 | 0.0826 |
| XGBoost | Cp | 0.0831 | 0.0828 | 0.0835 | 0.0828 |
| XGBoost | Ct | 0.0828 | 0.0829 | 0.0827 | 0.0826 |

- La imputación cambia los resultados en el tercer decimal; ninguna logra que B, C, Cp o Ct superen de forma sólida a A ni a la persistencia.
- El suavizado de Kalman con datos futuros (como en el artículo semilla) y el que usa solo el entrenamiento dan casi lo mismo, por lo que la fuga de información de ese suavizado no distorsiona estos números. Aun así, la versión sin fuga es la correcta de reportar.
- Con KNN y sin limpiar (pipeline original), NBEATSx Ct obtuvo el mejor MAE de validación (0.0710). Con el pipeline final esa ventaja desaparece, lo que sugiere que era frágil.

Resultados del pipeline original (KNN, sin limpiar) para comparación:

| modelo | grupo | MAE valid. | MAE retr. | RMSE valid. | RMSE retr. | MASE valid. | MASE retr. |
|---|---|---|---|---|---|---|---|
| Persistencia | ref | 0.0731 | 0.0830 | 0.1062 | 0.1243 | 0.8103 | 0.9166 |
| ARIMAX | A | 0.0735 | 0.0832 | 0.1055 | 0.1239 | 0.8147 | 0.9189 |
| ARIMAX | B | 0.0734 | 0.0829 | 0.1054 | 0.1237 | 0.8142 | 0.9155 |
| ARIMAX | C | 0.0738 | 0.0829 | 0.1055 | 0.1237 | 0.8184 | 0.9159 |
| ARIMAX | Cp | 0.0735 | 0.0829 | 0.1055 | 0.1237 | 0.8152 | 0.9158 |
| ARIMAX | Ct | 0.0740 | 0.0829 | 0.1056 | 0.1236 | 0.8207 | 0.9153 |
| XGBoost | A | 0.0729 | 0.0829 | 0.1054 | 0.1233 | 0.8081 | 0.9150 |
| XGBoost | B | 0.0725 | 0.0828 | 0.1048 | 0.1231 | 0.8046 | 0.9149 |
| XGBoost | C | 0.0729 | 0.0827 | 0.1053 | 0.1228 | 0.8086 | 0.9133 |
| XGBoost | Cp | 0.0726 | 0.0831 | 0.1050 | 0.1232 | 0.8056 | 0.9171 |
| XGBoost | Ct | 0.0730 | 0.0828 | 0.1058 | 0.1237 | 0.8096 | 0.9149 |
| NBEATSx | A | 0.0720 | 0.0832 | 0.1035 | 0.1240 | 0.7989 | 0.9190 |
| NBEATSx | B | 0.0719 | 0.0847 | 0.1026 | 0.1259 | 0.7967 | 0.9355 |
| NBEATSx | C | 0.0719 | 0.0851 | 0.1003 | 0.1255 | 0.7971 | 0.9392 |
| NBEATSx | Cp | 0.0720 | 0.0843 | 0.1024 | 0.1252 | 0.7983 | 0.9312 |
| NBEATSx | Ct | 0.0710 | 0.0857 | 0.0993 | 0.1261 | 0.7867 | 0.9461 |

### 6.5 Horizontes de 15 y 30 días, y longitud del historial

Persistencia (promedio sobre todos los pares origen–día, por eso difiere algo de la tabla 6.1): MAE a 15 días 0.101 (validación) y 0.1219 (retrospectiva); a 30 días 0.1295 y 0.1729. «Mejora %» es frente a la persistencia (negativo = peor). L es el número de días de historial.

**Horizonte 15 días**

| modelo | grupo | L | MAE valid | mejora % valid | MAE retro | mejora % retro |
|---|---|---|---|---|---|---|
| NBEATSx | A | 14 | 0.0986 | 2.3380 | 0.1227 | -0.7331 |
| NBEATSx | A | 28 | 0.0991 | 1.9173 | 0.1220 | -0.1080 |
| NBEATSx | A | 56 | 0.0996 | 1.4350 | 0.1234 | -1.2759 |
| NBEATSx | C | 14 | 0.0942 | 6.7753 | 0.1328 | -8.9746 |
| NBEATSx | C | 28 | 0.0954 | 5.5752 | 0.1270 | -4.2425 |
| NBEATSx | C | 56 | 0.0968 | 4.1972 | 0.1244 | -2.0758 |
| XGBoost dedicado | A | 14 | 0.0998 | 1.2229 | 0.1206 | 1.0329 |
| XGBoost dedicado | A | 28 | 0.0996 | 1.3962 | 0.1206 | 1.0255 |
| XGBoost dedicado | A | 56 | 0.0985 | 2.4600 | 0.1205 | 1.0788 |
| XGBoost dedicado | C | 14 | 0.0983 | 2.7018 | 0.1207 | 0.9406 |
| XGBoost dedicado | C | 28 | 0.0991 | 1.9047 | 0.1213 | 0.4803 |
| XGBoost dedicado | C | 56 | 0.0993 | 1.6906 | 0.1197 | 1.7313 |

**Horizonte 30 días**

| modelo | grupo | L | MAE valid | mejora % valid | MAE retro | mejora % retro |
|---|---|---|---|---|---|---|
| NBEATSx | A | 14 | 0.1262 | 2.5791 | 0.1792 | -3.6697 |
| NBEATSx | A | 28 | 0.1245 | 3.8463 | 0.1814 | -4.9441 |
| NBEATSx | A | 56 | 0.1253 | 3.2552 | 0.1765 | -2.0728 |
| NBEATSx | C | 14 | 0.1222 | 5.6499 | 0.1927 | -11.4642 |
| NBEATSx | C | 28 | 0.1197 | 7.5680 | 0.1858 | -7.4481 |
| NBEATSx | C | 56 | 0.1217 | 6.0533 | 0.1879 | -8.6757 |
| XGBoost dedicado | A | 14 | 0.1226 | 5.3596 | 0.1705 | 1.3886 |
| XGBoost dedicado | A | 28 | 0.1218 | 5.9905 | 0.1704 | 1.4266 |
| XGBoost dedicado | A | 56 | 0.1214 | 6.2836 | 0.1690 | 2.2630 |
| XGBoost dedicado | C | 14 | 0.1245 | 3.8777 | 0.1714 | 0.8469 |
| XGBoost dedicado | C | 28 | 0.1237 | 4.4717 | 0.1714 | 0.8821 |
| XGBoost dedicado | C | 56 | 0.1256 | 3.0101 | 0.1698 | 1.7948 |

- XGBoost dedicado mejora en las dos fases y en todas las ventanas (0.5 % a 6.3 %); la mejora en retrospectiva es de 0.5–2.3 %.
- Alargar el historial ayuda poco (XGBoost dedicado A a 30 días: de +1.4 % a +2.3 % en retrospectiva con L = 56).
- NBEATSx con clima (C) parece fuerte en validación (+5.6 a +7.6 %) y empeora hasta −11.5 % en retrospectiva; a 15 días es significativamente peor que la persistencia en el tramo final (p ≈ 0.012–0.016).
- La referencia «mismo día un año antes» se probó y no sirve: su MAE fue 0.45–0.53 S/kg, unas cuatro veces el de la persistencia.

### 6.6 Exploraciones que no mejoraron los resultados

Resultados de las exploraciones (hechas con el pipeline KNN original salvo indicación). Quedan implementadas y **apagadas** en la configuración; los números de esta subsección no están en archivos de resultados.

| Prueba | Implementación | Resultado |
|---|---|---|
| Variables de ventanas móviles (medias, desviaciones, spreads, lluvia acumulada 7–30 días) | `variables_extra` en `datos_modelado.py` | MAE de XGBoost sin cambio: validación 0.0726–0.0730, retrospectiva 0.0828–0.0838, frente a 0.0731 y 0.0830 de la persistencia. |
| Regiones en bloques semanales sin imputar y clima de largo plazo (anomalías a 30, 90, 180 días, heladas, días secos) | `semanal` | Sin mejora: validación 0.0725–0.0729, retrospectiva 0.0828–0.0833. Es solo una prueba de sensibilidad; el diseño del artículo sigue siendo diario. |
| GRU (32 unidades) con los mismos tensores que NBEATSx | eliminada | Igual o peor que NBEATSx: validación 0.0724–0.0733, retrospectiva 0.0850–0.0866. |
| Mezcla de cada modelo con la persistencia (25–75 %) | script de exploración | Reduce el daño de NBEATSx en retrospectiva pero no supera a la persistencia. |
| Ensamble de 3 semillas de NBEATSx | script de exploración | Baja algo el MAE de validación; no cambia la retrospectiva. |
| Acierto de dirección (sube/baja) | script de exploración | NBEATSx y XGBoost: 56–57 % en validación y 52–53 % en retrospectiva, cerca del 50 % del azar. |

## 7. Por qué las variables regionales y el clima no ayudan (hipótesis, no demostradas)

1. **Cobertura regional baja:** entre el 61 % y el 71 % de los días no hay dato regional real.
2. **Las regiones se mueven con Lima, no antes.** Correlación semanal con Lima: nivel 0.92 (Huánuco), 0.79 (Junín), 0.77 (Ayacucho); en cambios de precio, 0.48, 0.24 y 0.10 en la misma semana, pero con un rezago de una semana solo 0.12 (Huánuco), −0.03 (Junín) y 0.04 (Ayacucho).
3. **El clima actúa sobre la oferta con rezago de meses** (cultivo de 4–6 meses) y el clima de grilla (~50 km) mide mal heladas locales.
4. **No hay variable de oferta** (volumen que ingresa a Lima). No se encontró una serie histórica descargable.
5. **Cambio de régimen:** el error del tramo final es mayor (precio medio 1.59 S/kg y más volatilidad en 2026 que el promedio histórico de ~1.16).
6. **Pocas campañas:** ~10 años dan unos 10 ciclos para aprender la relación clima–cosecha–precio.

## 8. Limitaciones

- La retrospectiva ya fue consultada; sus resultados pueden ser optimistas.
- Ningún resultado positivo es significativo al 5 %.
- Solo hay predicciones puntuales; no hay intervalos de predicción.
- Selección de zonas productoras pendiente y fuente/establecimiento por verificar (sección 2).
- Los valores atípicos se trataron con una regla automática; no se verificaron contra la fuente.

## 9. Comparación con el artículo semilla (Nayak et al., 2024)

| Aspecto | Artículo semilla | Este trabajo |
|---|---|---|
| Frecuencia y horizonte | Semanal, 1 semana | Diaria, 7 días (y 15 y 30 como análisis complementario) |
| Imputación | Media, KNN, Kalman (suavizado); elige Kalman, aplicada **antes** de dividir | Último valor observado, causal; Kalman probado como sensibilidad |
| Validación | Una partición 90/10 | 3 validaciones temporales + tramo final, 3 semillas |
| Referencia ingenua | No incluida | Persistencia |
| Resultado de NBEATSx | MASE 0.93 (papa), 1.04 (tomate), 1.03 (cebolla) | MASE 0.80–0.96 en este trabajo (toda la tabla principal) |

Observaciones sobre el artículo semilla (a tratar con cautela al citarlo): un MASE cercano a 1 significa rendimiento similar al ingenuo; los demás modelos tienen MASE de 2 a 8, lo que sugiere líneas base débiles; las métricas de NBEATSx en entrenamiento (Tablas 11–13) coinciden exactamente con las de prueba (Tablas 7–9) para cebolla y papa; y el suavizado de Kalman antes de dividir introduce fuga de información.

## 10. Reproducibilidad

```bash
.venv/bin/python -m pip install -r requirements.txt
# notebooks 01 a 08 en orden (04 ARIMAX tarda unos 27 min; el resto, pocos minutos)
cd src
../.venv/bin/python experimentos.py imputacion          # tabla 3.4
../.venv/bin/python experimentos.py efecto_imputacion   # tabla 6.4
../.venv/bin/python experimentos.py horizontes 7 14     # 6.3
../.venv/bin/python experimentos.py escenarios         # 6.3b (H1, H2 y persistencia)
../.venv/bin/python experimentos.py horizontes 30 56    # 6.5 (H y L variables)
```

Configuración en `configs/modelado.json`. Opciones: `imputacion` (`knn`, `ultimo`, `kalman_train`, `kalman_total`), `limpiar_atipicos`, `xgboost.variables_extra`, `xgboost.semanal`.

**Archivos de resultados:** `reports/resultados/tabla_articulo.csv`, `ajustes_*.csv`, `reports/resultados/experimentos/*.csv`.

## 11. Bitácora de cambios del código

| Cambio | Archivo |
|---|---|
| Imputación por último valor observado con variable de días desde la última observación | `src/datos_modelado.py` (`imputar_ultimo`) |
| Imputación Kalman (con y sin fuga) como opción | `src/datos_modelado.py` (`imputar_kalman`) |
| Limpieza causal de atípicos | `src/datos_modelado.py` (`limpiar_atipicos`) |
| Variables de ventana y semanales (apagadas) | `src/datos_modelado.py` (`variables_extra`), `src/modelo_xgboost.py` |
| XGBoost dedicado por día | `src/modelo_xgboost_dedicado.py`, `notebooks/08_xgboost_dedicado.ipynb` |
| Fila nueva en la tabla del artículo | `src/metricas.py` (`tabla_articulo`) |
| Experimentos reproducibles | `src/experimentos.py` |
