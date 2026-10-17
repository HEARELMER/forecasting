# Reporte de Auditoría de Datos y Selección de Serie Objetivo
**Proyecto:** Replicación metodológica *Sci Rep 2024* para Papa en el Perú  
**Alcance:** Cobertura Nacional · Nivel Mensual y Panel · 2015-2026  
**Fecha de ejecución:** Octubre 2026  

---

## 1. Cobertura y Selección del Producto Objetivo

De los 17 productos catalogados en `SISAGRI_PAPA` (289,705 filas), **"PAPA (agrupa mejoradas y nativas)"** concentra la máxima cobertura espacial y temporal a nivel nacional, superando ampliamente a las variedades aisladas:

| Producto en SISAGRI | Filas | Deptos c/ Precio | Meses-Depto c/ Precio | Rango Años | Meses/Año | Cobertura Temporal |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **PAPA (agrupa mejoradas y nativas)** | **109,379** | **19** | **1,607** | **2015–2026** | **12** | **136 meses continuos** |
| PAPA NATIVA (agrupa papas nativas) | 56,827 | 12 | 682 | 2015–2026 | 12 | Discontinua en costa |
| PAPA COLOR (agrupa mejoradas de color) | 54,137 | 12 | 872 | 2015–2026 | 12 | Inicia precios en 2016 |
| PAPA MEJORADA (Agrupa papas mejoradas) | 41,803 | 11 | 751 | 2015–2026 | 12 | 11 deptos |
| Variedades específicas (Canchan, Yungay, etc.) | 27,559 | 1–4 | <130 c/u | 2015–2026 | 1–12 | Focalizadas localmente |

> **Decisión:** Se selecciona **"PAPA (agrupa mejoradas y nativas)"** como la base canónica para modelar el mercado nacional de papa.

---

## 2. Cobertura Departamental y Control de Ayacucho

En `SISAGRI_PAPA`, 19 departamentos registran actividad de cultivo de papa en el periodo continuo **febrero 2015 a mayo 2026** (136 meses calendario):

| Departamento | Meses c/ Precio > 0 | % Cobertura Temporal | Precio Medio (S/ / kg) | Producción Total (t) | % Producción Nac. |
|:---|:---:|:---:|:---:|:---:|:---:|
| **AREQUIPA** | 130 | 95.6% | 0.9854 | 3,685,449 | 12.50% |
| **PIURA** | 130 | 95.6% | 1.1520 | 230,691 | 0.78% |
| **AMAZONAS** | 129 | 94.9% | 1.2717 | 34,812 | 0.12% |
| **APURIMAC** | 129 | 94.9% | 0.9092 | 2,372,557 | 8.05% |
| **ANCASH** | 128 | 94.1% | 1.1647 | 1,282,682 | 4.35% |
| **TACNA** | 125 | 91.9% | 1.5682 | 89,673 | 0.30% |
| **AYACUCHO (Control)** | **123** | **90.4%** | **0.9529** | **3,272,091** | **11.10%** |
| **ICA** | 116 | 85.3% | 0.9907 | 1,334,267 | 4.53% |
| **CAJAMARCA** | 108 | 79.4% | 1.1075 | 1,453,446 | 4.93% |
| **CUSCO** | 99 | 72.8% | 1.2712 | 3,927,178 | 13.32% |
| **LIMA** | 82 | 60.3% | 0.8325 | 433,189 | 1.47% |
| **PUNO** | 55 | 40.4% | 1.5743 | 6,605,817 | 22.41% |
| **LAMBAYEQUE** | 46 | 33.8% | 0.7892 | 19,815 | 0.07% |
| **JUNIN** | 45 | 33.1% | 0.7142 | 1,221,675 | 4.14% |
| **HUANUCO** | 43 | 31.6% | 0.6852 | 1,337,259 | 4.54% |
| **MOQUEGUA** | 42 | 30.9% | 1.0185 | 21,437 | 0.07% |
| **LA LIBERTAD** | 42 | 30.9% | 0.9227 | 1,503,122 | 5.10% |
| **PASCO** | 38 | 27.9% | 0.7377 | 498,970 | 1.69% |
| **HUANCAVELICA** | 26 | 19.1% | 0.5874 | 154,606 | 0.52% |

*Control Ayacucho:* Se exportaron sus **65,554 filas crudas** a `analysis/AYACUCHO_PAPA_filas.csv`. Ayacucho tiene 113 distritos y 123 meses de precio (90.4% de continuidad), aportando el **11.10%** de la oferta nacional.

---

## 3. Hallazgos y Patologías Críticas de los Datos

1. **Registros múltiples por distrito-mes:** En el producto principal hay **0 duplicados exactos**, pero **30,656 filas (28.03%)** comparten clave `(UBIGEO, AÑO, MES)` con valores numéricos distintos (agencias agrarias reportando sectores independientes). Se consolidaron a 87,691 registros únicos sumando volúmenes y ponderando precio por producción.
2. **Precios en cero como dato faltante:** En SISAGRI crudo, el **59.61% de las filas tienen precio = 0 o NaN**. Al agregar a nivel nacional mensual ponderado, la cobertura es del **100% (136 de 136 meses con precio > 0)**, con un promedio de **12.0 departamentos aportantes por mes**.
3. **Quiebre estructural 2022–2023:** El precio medio pre-2022 fue **S/ 0.9416 / kg** y post-2022 subió a **S/ 1.2599 / kg (+33.8%)**, alcanzando un pico histórico de **S/ 2.3607 / kg en octubre 2022** debido a la crisis global de fertilizantes (urea), sequías y alza de costos de transporte.
4. **Invalidez de DATA_VBP como fuente de precios:** En `DATA_VBP_PAPA`, en los **19 departamentos (100.0%)** el precio es exactamente idéntico (**S/ 0.451681**) en todos los años y meses, y cumple estrictamente $VBP = \text{PRODUCCION} \times 0.451681 / 1000$ (error < $10^{-6}$). Corresponde al deflactor de año base 2007 para calcular PBI real; **carece de variabilidad temporal y queda descartado**.

---

## 4. Estadísticos de la Serie Nacional Mensual (A)

*Periodo: Febrero 2015 – Mayo 2026 (N = 136 meses continuos, 0 faltantes)*

- **Media:** S/ 1.0641 / kg · **Std:** S/ 0.3330 / kg · **Min:** S/ 0.3965 (junio 2018) · **Max:** S/ 2.3607 (octubre 2022)
- **CV:** 0.3129 (31.29%) · **Asimetría:** 0.5728 · **Curtosis:** 0.9839
- **Normalidad:** Shapiro-Wilk $W = 0.9775$ ($p = 0.0239$); Jarque-Bera $JB = 12.9223$ ($p = 0.0016$). **Rechaza normalidad** por cola derecha y quiebre de 2022.
- **Estacionariedad (ADF):**
  - *Niveles:* Estadístico ADF = $-3.3736$ ($p = 0.0119$ < 0.05). Estacionaria al 5% (valor crítico: $-2.883$).
  - *Primera Diferencia:* Estadístico ADF = $-6.7818$ ($p = 2.49 \times 10^{-9}$). Altamente estacionaria.
- **Autocorrelación:** Rezago 1 $\rho_1 = 0.8366$ (fuerte inercia autoregresiva); Rezago 12 $\rho_{12} = 0.1249$.
- **Robustez de composición:** La correlación con la versión de composición fija (10 departamentos con $\ge 90$ meses) es **$r = 0.9712$** ($p < 10^{-15}$), garantizando que las fluctuaciones no son artefacto de departamentos entrantes/salientes.

---

## 5. Variables Exógenas y Dinámica Estacional

- **Estacionalidad de la producción:** Mayo es el mes pico nacional (**607,414 t promedio**), mientras que enero es el valle (**101,090 t**), con un ratio pico/valle de **6.01x**.
- **Correlación cruzada Precio vs Exógenas:**
  - *Producción Total:* Rezago 0: $r = +0.0139$; Rezago 1: $r = -0.1441$; **Rezago 2: $r = -0.2399$ ($p = 0.0052$)**; **Rezago 3: $r = -0.2556$ ($p = 0.0030$)**.
  - *Superficie Cosechada:* Rezago 0: $r = +0.0253$; **Rezago 2: $r = -0.2255$ ($p = 0.0088$)**; **Rezago 3: $r = -0.2462$ ($p = 0.0043$)**.
  - *Superficie Sembrada:* **Rezago 0: $r = -0.2205$ ($p = 0.0099$)**; Rezago 1: $r = -0.1010$.
  *Interpretación económica:* La presión a la baja sobre el precio se manifiesta con **2 a 3 meses de retardo** tras los grandes picos de cosecha, constituyendo un predictor exógeno robusto según la metodología del artículo de referencia.

---

## 6. Comparativa de Alternativas y Recomendación de Serie Objetivo

| Criterio | (A) Serie Nacional Mensual | (B) Panel Depto × Mes | Semanal PRECIO_CHACRA |
|:---|:---:|:---:|:---:|
| **N° Observaciones** | **136 meses** | **2,584 celdas (1,636 c/ precio)** | 298 semanas (3,002 registros) |
| **Horizonte Temporal** | Feb 2015 – May 2026 (11.3 años) | Feb 2015 – May 2026 (11.3 años) | Ene 2020 – Oct 2025 (5.8 años) |
| **Datos Faltantes** | **0.0% (100% continua)** | **36.7% vacíos en precio** | Discontinuidad por feriados/semanas |
| **Variedades cubiertas** | Mejoradas y Nativas | Mejoradas y Nativas | Solo Papa Blanca |
| **Correlación con Chacra** | Referencia base | — | $r = 0.7150$ ($p < 10^{-11}$) |
| **Split 90/10 Train/Test** | **122 Train / 14 Test (corte 2025-04)** | **2,318 Train / 266 Test (corte 2025-04)** | 2,693 Train / 309 Test (corte 2025-03) |

### Recomendación Metodológica:

1. **Serie Principal Recomendada: Alternativa (A) Serie Nacional Mensual Ponderada.**  
   Es la única serie 100% continua (sin imputaciones artificiales), con representatividad macroeconómica real de todo el Perú y directamente alineada con el paper *Sci Rep 2024*. Para mitigar la limitación del tamaño de muestra ($N = 136$ pasos temporales), la arquitectura de Deep Learning debe emplear regularización estricta (Dropout, Weight Decay), ventanas deslizantes cortas ($L = 6$ a $12$ meses) y modelos eficientes (LSTM/GRU de pocas capas) incorporando producción y siembra rezagadas como variables exógenas.
2. **Serie Secundaria para Enriquecimiento / Pre-entrenamiento: Alternativa (B) Panel.**  
   Los 11 departamentos con $\ge 60$ meses aportan 1,514 observaciones. Puede utilizarse en una segunda fase mediante un esquema de *Multi-Task Learning* o entrenamiento conjunto con *Entity Embeddings* departamentales.

---

## 7. Dudas y Preguntas Metodológicas sin Resolver

1. **Naturaleza de `VERDE_ACTUAL`:** SISAGRI no documenta si la columna representa stock de hectáreas en pie al cierre de mes o superficie acumulada durante la campaña.
2. **Subregistro estructural en Puno y Junín:** Puno genera el 22.41% de la producción nacional pero solo tiene precio registrado en el 40.4% de los meses; Junín produce el 4.14% con 33.1% de meses con precio. Se debe evaluar si en los meses sin cotización el productor opera bajo autoconsumo/semilla o si existió falla de captura en las agencias agrarias.
3. **Tratamiento del quiebre exógeno de 2022 en el Test Split:** La partición 90/10 ubica el conjunto de prueba en 2025–2026 (periodo post-inflacionario). Es necesario determinar si se incluirá un índice de precios de insumos/fertilizantes como variable exógena adicional para evitar sesgo de nivel.
