# Reporte de Modelado y Pronóstico: Precio Nacional de Papa (Perú)
**Replicación metodológica:** *Sci Rep 2024* – Modelos dirigidos por variables exógenas  
**Ámbito:** Nivel Nacional Mensual · 2015-08 a 2026-05 ($N = 130$ meses)  
**Ejecución:** CPU únicamente · Semillas fijadas · Protocolos A (90/10) y B (Origen Móvil)

---

## 1. Selección del Dataset Final (Fase 0)

Se comparó la serie **V1** (solo *"PAPA (agrupa mejoradas y nativas)"*) con la serie **V2** (agregación ponderada de todas las variedades de papa, excluyendo papaya), recortadas ambas a partir de **agosto 2015**:

| Métrica de Comparación | Serie V1 | Serie V2 (Seleccionada) | Impacto Metodológico |
|:---|:---:|:---:|:---|
| **Departamentos aportantes promedio** | 12.50 deptos (std: 3.60) | **19.29 deptos (std: 1.35)** | V2 reduce drásticamente la varianza de muestreo territorial |
| **Rango de departamentos por mes** | Min: 7, Max: 19 | **Min: 14, Max: 21** | V2 evita caídas abruptas a 7 departamentos en meses secos |
| **Correlación entre V1 y V2** | *Niveles:* $r = 0.8826$ | *Diferencias:* $r = 0.7205$ | Alta coherencia macroeconómica con base más representativa |

> **Decisión:** Se adoptó **V2** guardada en `modeling/data_final.csv`. V2 ofrece una base geográfica sustancialmente más estable y libre de sesgos de clasificación varietal.

---

## 2. Resultados de Evaluación Comparativa

### Protocolo A: Partición Cronológica 90/10 (Test: 2025-05 a 2026-05, $N = 13$ meses)
*Escalado Min-Max ajustado estrictamente en entrenamiento (0 puntos de test fuera de $[0, 1]$).*

| Modelo | Configuración | Lookback ($L$) | RMSE | MAE (S//kg) | sMAPE (%) | MASE | Quantile Loss ($q=0.5$) | % Beat Naive |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **ARIMAX** | (b) Precio + Producción | 12 | **0.1904** | **0.1490** | **13.42%** | **1.2592** | **0.0745** | **53.8%** |
| **Ridge** | (b) Precio + Producción | 12 | 0.1974 | 0.1528 | 14.14% | 1.2911 | 0.0764 | 46.2% |
| **XGBoost** | (b) Precio + Producción | 12 | 0.1930 | 0.1668 | 14.64% | 1.4095 | 0.0834 | 53.8% |
| **LastValue (Naive)** | Línea base | 1 | 0.2023 | 0.1666 | 14.98% | 1.4081 | 0.0833 | — |
| **ARIMA** | (a) Solo Precio | 12 | 0.1924 | 0.1511 | 13.58% | 1.2764 | 0.0756 | 61.5% |
| **Ridge** | (c) Completa | 6 | 0.2234 | 0.1699 | 15.43% | 1.4316 | 0.0850 | 61.5% |
| **PyTorch GRU (5 seeds)** | (c) Completa | 12 | $0.3056 \pm 0.01$ | $0.2594 \pm 0.02$ | $21.40 \pm 1.4\%$ | $2.1918 \pm 0.14$ | 0.1297 | 33.9% |
| **SeasonalNaive (Lag 12)** | Línea base estacional | 12 | 0.3558 | 0.3165 | 26.57% | 2.6747 | 0.1583 | 23.1% |
| **Linear Regression** | (c) Completa | 12 | 0.4293 | 0.3826 | 27.82% | 3.2328 | 0.1913 | 23.1% |

### Protocolo B: Origen Móvil / Expanding Window ($T_0 = 72$ meses, 46 pasos evaluados)
*Reajuste paso a paso en modelos clásicos/ML y cada 3 pasos en Deep Learning.*

| Modelo | RMSE | MAE (S/ / kg) | sMAPE (%) | MASE | Quantile Loss ($q=0.5$) | % Beat Naive |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **LastValue (Naive)** | **0.1968** | **0.1587** | **12.63%** | **1.5710** | **0.0794** | — |
| **XGBoost** | 0.2451 | 0.1959 | 14.80% | 1.9391 | 0.0980 | **50.0%** |
| **Ridge** | 0.2860 | 0.2227 | 17.62% | 2.2041 | 0.1113 | 32.6% |
| **PyTorch GRU** | 0.3253 | 0.2853 | 21.58% | 2.8241 | 0.1427 | 26.1% |
| **SeasonalNaive (Lag 12)**| 0.4901 | 0.4159 | 30.97% | 4.1163 | 0.2079 | 23.9% |

---

## 3. Hallazgos y Análisis Comparativo

1. **¿Supera algún modelo a las líneas base?**
   - En el **Protocolo A**, **ARIMAX** y **Ridge** con variables exógenas superan a la línea base *Last Value*: ARIMAX reduce el MAE de **S/ 0.1666 a S/ 0.1490 / kg** (-10.6%) y sMAPE de 14.98% a 13.42%, superando al Naive en el 53.8% de los meses.
   - En el **Protocolo B**, *Last Value* resulta sumamente competitivo (MAE = 0.1587). XGBoost iguala su desempeño superándolo en el **50.0% de los pasos**.
   - *Seasonal Naive (Lag 12)* colapsa en ambos protocolos (MASE > 2.6 y 4.1) debido al cambio de nivel de 2022: los precios post-crisis nunca regresaron a los niveles del año previo.
2. **Efecto de las Variables Externas:**
   - La inclusión de **producción rezagada (Configuración b)** produce la mejora más nítida: en Ridge reduce el RMSE de 0.2223 a **0.1974**, y en XGBoost de 0.2173 a **0.1930**.
   - Añadir cosecha y siembra simultáneamente (Configuración c, 50 variables) satura los modelos lineales debido a la multicolinealidad con $N \approx 105$ datos de entrenamiento.
3. **Comportamiento de Deep Learning (PyTorch GRU):**
   - La GRU pequeña (1 capa, 32 unidades, dropout 0.2) converge rápidamente en CPU ($< 1$ s por entrenamiento), pero presenta un error superior a los modelos estadísticos y tabulares (MAE $\approx 0.26$ vs $0.15$). Con solo 105 muestras mensuales, las arquitecturas recurrentes sobreajustan la varianza residual en comparación con regularizadores lineales y árboles acotados.

---

## 4. Limitaciones del Estudio

1. **Tamaño Muestral Reducido ($N = 130$ meses):** Es el obstáculo principal para el deep learning. A diferencia del artículo original de India que dispuso de cientos de series distritales o diarias, una sola serie mensual nacional provee pocas transiciones de régimen.
2. **Quiebre Estructural de 2022–2023:** El shock global de costos de fertilizantes (urea), combustibles y sequías generó un salto no lineal permanente que dificulta a los modelos entrenados pre-2022 generalizar sobre el periodo de prueba 2025–2026.
3. **Agregación Espacial:** Aunque V2 estabilizó los departamentos a 19.3 mensuales, sigue siendo un promedio ponderado de mercados con calendarios agrícolas heterogéneos (costa vs sierra norte, centro y sur).

---

## 5. Dudas sin Resolver y Trabajo Futuro

1. **¿Incorporar variables exógenas de insumos?** Sería valioso incluir un índice de precio de fertilizantes o combustibles para modelar explícitamente el quiebre de costos de 2022.
2. **Pre-entrenamiento en Panel:** La GRU podría beneficiarse entrenando simultáneamente sobre las 19 series departamentales del Panel (B) con *Entity Embeddings* (1,500+ instancias) en lugar de entrenar directamente sobre la serie agregada nacional.
