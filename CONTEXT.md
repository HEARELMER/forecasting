# Contexto para Codex: metodología de predicción del precio de Canchán

## Avance actual: NBEATSx oficial con tres semillas

Se ejecutó `06_nbeatsx.ipynb`: historial de siete días, tres folds y tres semillas por
grupo A/B. Clase oficial NeuralForecast 3.3.0, bucle PyTorch explícito para ventanas/máscaras;
salida interna de ocho pasos que descarta D y evalúa D+1…D+7, con precios hasta D−1.
Red pequeña identity/exogenous, bloques [2,1], MLP 64/64; hasta 600 pasos, MAE,
normalización por ventana solo con historial. Regiones KNN k=10 sin Min–Max y solo históricas.
MAE medio de validación: NBEATSx A aprox. 0.081808, B 0.080987, persistencia 0.082411,
XGBoost A historial7 0.097791 S/kg. La mejora de B es pequeña y exploratoria;
no se volvió a evaluar test ni se entrenó GRU. Reporte: `reports/nbeatsx_7d/informe.md`.
Se guardaron los 18 checkpoints CV y seis reajustes finales, sin elegir la mejor semilla.

## Avance más reciente: comparación de longitud de historial

Se ejecutó `05_comparacion_historiales.ipynb`, comparando 7/14/30/60/180 días
con Lima/calendario y horizonte de siete días, profundidad 3 y mismos ejemplos/folds.
Siete días obtuvo el menor MAE medio de validación (aprox. 0.097791 S/kg), casi
empatado con 60; mejora aprox. 3.3% frente a 180. Persistencia sigue mejor en esos
folds (aprox. 0.082411 S/kg). No se volvieron a evaluar métricas ni predicciones de test.
Se guardó el modelo elegido reajustado con todo train y 64 árboles. Informe:
`reports/historiales_7d/informe.md`. Es selección exploratoria, sin mejora independiente demostrada.

## Experimento más reciente: siete días y comparación de Min–Max

El usuario autorizó reducir el horizonte a siete precios diarios (D+1…D+7), conservando
el avance de 90 días, y comparar normalización para KNN. Historial de 180 días hasta D−1.
Se ejecutó `04_xgboost_7dias.ipynb`: tres validaciones temporales dentro de train,
XGBoost A/B y KNN k=10 con/sin Min–Max. El escalado no mejoró la validación media y
se seleccionó sin escalado. La referencia de último valor superó al XGBoost en test a siete días.
Resultados en `reports/xgboost_7d/informe.md`. Es una revisión exploratoria: este mismo
periodo de test ya se había examinado a 90 días. No ajustar candidatos para mejorar test.
Solo se entrenó XGBoost; no se incorporó clima ni se cambiaron raw/corte 80/20.

## Actualización local: KNN y primer experimento XGBoost

El resumen de preparación original más abajo describe la etapa 01, no todo el estado actual.
Se implementaron `02_preprocesamiento_modelado.ipynb` y `03_xgboost.ipynb`.
Horizonte acordado: 90 precios diarios D+1 a D+90, emisión al cierre D, precios hasta D−1;
disponibilidad aún provisional. KNN temporal eligió k=10 en validación; sin Min–Max.
Se conserva el corte original 80/20 y validación interna desde 2022-08-01.
Entrenado únicamente XGBoost: A (Lima/calendario) y B (A/regiones), modelo directo
compartido entre horizontes, con rezagos/resúmenes de 180 días y calendario futuro.
Selección por MAE en validación, profundidades 3/5, hasta 800 árboles y parada temprana.
El test ya fue evaluado: no usarlo para ajustar nuevos hiperparámetros.
Resultados y límites en `reports/xgboost_90d/informe.md`; no se presume mejora regional.
Clima, GRU y NBEATSx siguen pendientes. Se conservan fuentes y preparación anteriores.

## Propósito de este archivo

Usa este contexto para continuar el proyecto existente, siguiendo la organización de **Study methodology** de Nayak et al. (2024). Adapta la metodología, no la copies literalmente ni presentes como realizadas etapas pendientes. Primero inspecciona README.md, AGENTS.md, notebooks, src, data y reportes existentes. Reutiliza la preparación auditada y conserva raw. No rehagas todo desde cero.

El usuario prefiere respuestas breves en español, notebooks Jupyter ordenados, explicaciones en Markdown y código limpio con pocos comentarios. No cambies a frecuencia semanal. No amplíes las variables ni los modelos sin una justificación concreta.

## 1. Investigación y alcance acordados
f
**Título propuesto:** Predicción de precios diarios de papa Canchán en el Mercado Mayorista de Lima: aporte de precios regionales y variables meteorológicas.

- Objetivo de predicción: precio promedio diario mayorista de Canchán en Lima, en S/kg según confirmación del usuario.
- Ayacucho, Junín y Huánuco son fuentes de precios externos, no objetivos separados.
- Clima propuesto: precipitación y temperatura de zonas productoras seleccionadas de esas tres regiones, no automáticamente sus capitales.
- Calendario: día de la semana, mes/estacionalidad anual y feriados nacionales de Perú.
- La investigación evaluará el aporte de grupos de variables externas, además de comparar modelos.
- La app, rentabilidad y recomendaciones de siembra son aplicaciones futuras, no resultados demostrados por este estudio.
- Horizonte y momento de emisión del pronóstico: **pendientes**. Datos diarios no significa horizonte de un día. No crear etiquetas ni ventanas sin definirlo.
- La denominación de un establecimiento específico de Lima no consta en los reportes auditados: verificar antes de afirmarla en el artículo.

**Pregunta:** ¿En qué medida los precios regionales y las variables meteorológicas mejoran la predicción del precio diario de Canchán en Lima frente a su propio historial y calendario?

**Hipótesis por evaluar:** los precios regionales aportan una reducción del error; el clima aporta una reducción adicional. No garantizar ninguna de ellas ni la superioridad de una arquitectura.

### 1.1. Qué problema queremos resolver

**Problema práctico:** agricultores y otros actores necesitan anticipar el precio de venta de la papa para planificar. Una serie histórica de precios permite describir lo ocurrido, pero por sí sola no demuestra cuánto puede anticiparse el mercado. La fluctuación de Canchán debe cuantificarse con sus datos; no atribuir pérdidas económicas concretas sin evidencia.

**Problema científico:** determinar si información de otros mercados y de condiciones meteorológicas aporta señales predictivas adicionales al historial de Lima. No sabemos de antemano si las regiones anticipan a Lima, si los precios se mueven simultáneamente o si el clima mejora la predicción una vez considerado el historial. Agregar variables puede ayudar, no aportar o empeorar por ruido y faltantes.

**Qué no pretendemos demostrar:** causalidad económica del clima o de un mercado sobre otro, rentabilidad de sembrar, recomendaciones agronómicas ni que una red profunda siempre supera a modelos simples. Un efecto predictivo fuera de muestra no equivale a efecto causal.

### 1.2. Por qué Canchán y por qué Lima

- Una sola variedad evita mezclar precios de productos distintos; aun así, revisar diferencias de calidad y metodología de cotización.
- Canchán tiene un antecedente peruano directo, útil para comparar el alcance de nuestra propuesta.
- El usuario dispone de una serie de Lima extensa y mucho más continua que las regionales: según la auditoría, 4.286 precios válidos entre 2015-01-02 y 2026-10-24.
- Lima es el mercado de referencia elegido para el estudio. Su papel comercial o liderazgo de precios debe respaldarse con fuentes; no asumir causalidad o liderazgo nacional por elección del objetivo.
- La relevancia productiva general de papa y la importancia comercial específica de Canchán requieren referencias distintas. No usar estadísticas de papa total como si fueran de Canchán.

### 1.3. Objetivos de la investigación

**General:** evaluar el aporte de precios regionales y variables meteorológicas a la predicción diaria del precio de Canchán en Lima, comparando NBEATSx, GRU y XGBoost con referencias sencillas.

**Específicos:**

1. Consolidar y caracterizar precios comparables con trazabilidad de unidades, fechas y faltantes.
2. Cuantificar el aporte de precios de Ayacucho, Junín y Huánuco frente al historial de Lima y calendario.
3. Cuantificar la mejora adicional del clima de zonas productoras seleccionadas.
4. Comparar error fuera de muestra y costo de entrenamiento de los modelos bajo condiciones comparables.

### 1.4. Datos y variables concretas

| Grupo | Variables propuestas | Estado | Función y restricciones |
|---|---|---|---|
| Objetivo | `precio_lima`, promedio mayorista en S/kg | Disponible y auditado según informe | Precio futuro a predecir; el historial también es entrada |
| Precios regionales | `precio_ayacucho`, `precio_junin`, `precio_huanuco` en S/kg | Disponibles con cobertura baja | Entradas históricas; verificar hora de publicación y no usar cotizaciones futuras |
| Precipitación | Precipitación diaria por ubicación productora | Pendiente de selección espacial y descarga | Condiciones que podrían afectar producción, cosecha y abastecimiento; comprobar aporte, no asumirlo |
| Temperatura | Temperatura diaria por ubicación; media y/o máxima/mínima según definición final | Pendiente | Condiciones térmicas; definir conjunto concreto y unidades antes del experimento |
| Calendario | Día de semana, mes, día del año, `es_feriado` | Generado según informe | Fechas futuras conocidas; `nombre_feriado` se conserva como metadato, no debe entrar automáticamente como texto al modelo |
| Calidad/disponibilidad | Indicadores de ausencia y antigüedad de última cotización | Ausencia ya generada; antigüedad pendiente | Distinguir datos observados de imputados y cotizaciones desactualizadas |
| Variables derivadas | Rezagos y resúmenes de precios/clima | Pendientes | Construir solo con pasado y después de fijar horizonte; no son nuevas fuentes |

Fuente de precios indicada por el usuario: SISAP/MIDAGRI. El informe auditado no conserva la URL ni acredita por sí solo la entidad emisora: completar la trazabilidad documental antes de citarla como verificación independiente.

Fuente meteorológica propuesta: NASA POWER. Usar códigos y unidades de metadatos; candidatos mencionados: `PRECTOTCORR`, `T2M`, `T2M_MAX`, `T2M_MIN`. No descargar variables adicionales por defecto ni afirmar que la semilla utilizó exactamente máximas y mínimas. No llamar “estación” a una celda de datos de grilla.

**Sin incorporar por ahora:** agroquímicos/fertilizantes, combustible, BCRP, tipo de cambio, ENSO, otras variedades, sustitutos, bloqueos construidos manualmente, producción y superficie mensuales como predictores. No están prohibidos para siempre, pero no ampliar el alcance actual con ellos.

**Uso auxiliar de datos productivos:** el archivo con AÑO, MES, UBIGEO, ubicación, PRODUCTO, SIEMBRA, COSECHA, PRODUCCION, VERDE_ACTUAL y PRECIO_CHACRA puede orientar la identificación de zonas productoras. Agrupa papa mejorada y nativa; no identifica Canchán ni destino de venta. Ceros y unidades requieren verificar su significado. No interpolarlo ni incorporarlo al modelo automáticamente.

### 1.5. Cómo elegiremos las zonas del clima

1. Identificar zonas productoras dentro de Ayacucho, Junín y Huánuco con documentación oficial y datos disponibles, preferentemente relacionados con Canchán y abastecimiento hacia Lima.
2. Distinguir tres evidencias: producir papa, producir Canchán y abastecer Lima. No son equivalentes.
3. Seleccionar coordenadas representativas del cultivo, no capitales por comodidad. Número de puntos y agregación espacial pendientes de justificar.
4. Conservar los datos por punto y metadatos. Si se genera un resumen regional, documentar si es promedio simple o ponderado y el origen de pesos, evitando pesos derivados del futuro de prueba.
5. Si dos puntos corresponden a la misma celda NASA, no tratarlos como observaciones meteorológicas independientes.

La lista de departamentos está propuesta por su relevancia documentada para Canchán; no se afirma que exista un ranking de toneladas de esa variedad ni que sus mercados abastezcan necesariamente Lima. No detener la configuración de precios por esperar el clima, pero mantenerlo como componente pendiente del estudio completo.

### 1.6. Cómo pensamos trabajar

**Tipo de trabajo:** estudio empírico comparativo y de aporte de variables. No proponemos una arquitectura nueva. La comparación no se limita a indicar quién gana: intenta explicar qué grupos de información ayudan y si su utilidad depende del modelo y del horizonte.

**Secuencia:** auditar y alinear fuentes → definir disponibilidad y horizonte → preparar entradas sin fuga → configurar modelos → entrenar con validación interna → evaluar una vez el diseño congelado sobre test → analizar aporte y límites. Organizar esta secuencia bajo las cinco etapas de la semilla, detalladas abajo.

**Comparación central:** A (Lima + calendario), B (A + precios regionales), C (B + clima). Repetir las configuraciones en cada modelo entrenable compatible. La diferencia B–A estima aporte predictivo regional; C–B estima aporte adicional del clima condicionado a los precios regionales. No permite atribuir el efecto causal individual de cada región ni de lluvia frente a temperatura. Añadir A + clima es opcional si se desea separar mejor los aportes.

**Decisiones ya fijadas:** frecuencia diaria, Lima como objetivo, regiones como externas, 80/20 cronológico, notebook ordenado, raw inmutable y trazabilidad. **Decisiones aún abiertas:** horizonte, emisión/actualización, validación interna concreta, imputación causal, puntos climáticos y presupuesto final de ajuste. No presentar propuestas como acuerdos cerrados ni cambiar las decisiones fijadas silenciosamente.

### 1.7. Artículo, antecedentes y contribución

- Semilla principal: Nayak et al. (2024), precio y meteorología en India; aporta la organización de cinco etapas.
- Antecedente internacional complementario: Manogna et al. (2025), *Enhancing agricultural commodity price forecasting with deep learning*, DOI 10.1038/s41598-025-05103-z. Comparación con precios diarios; no asumir que sus ganadores ganarán aquí.
- Antecedente peruano directo: Evangelista Gamarra et al. (2026), *Forecasting Wholesale Prices of Canchan potatoes using artificial intelligence models with data from the Ministry of Agrarian Development and Irrigation of Peru (2020–2025)*, DOI 10.3389/fsufs.2026.1883363. Recomienda ampliar variables, incluida meteorología. Su texto menciona precios en chacra/minoristas y también limitaciones sobre variables externas: revisar entradas efectivas antes de describirlo como univariado.
- No afirmar “primera investigación peruana sobre Canchán”. El vacío específico y la novedad requieren revisar literatura, no se garantizan con este contexto.
- Artículo en español para el curso, formato Springer LNCS de una columna como referencia SIMBig. Versión completa prevista: 7–12 páginas incluyendo referencias; avance inicial centrado en título, introducción (problema, pregunta e hipótesis) y trabajos relacionados.
- Las estadísticas productivas elegidas son de 2025 según filtros de capturas, para papa total. El borrador anterior mezclaba otro periodo: no reutilizar cifras sin verificar año y filtros. No traducir VBP a ganancia ni porcentajes generales de venta a comercialización de Canchán.
- Resultados todavía pendientes. La preparación 80/20 no demuestra desempeño predictivo.


## 2. Artículo semilla y correspondencia

Nayak et al. (2024), *Exogenous variable driven deep learning models for improved price forecasting of TOP crops in India*. Scientific Reports 14:17203. DOI: 10.1038/s41598-024-68040-3.

La sección Study methodology organiza el trabajo en cinco etapas:

1. **Data Collection** — recolección de datos.
2. **Data Pre-processing** — preparación de datos.
3. **Model Compilation** — configuración de modelos.
4. **Model Training** — entrenamiento.
5. **Model Evaluation** — evaluación.

El artículo también desarrolla model building, training y hyperparameter tuning. Usa los cinco nombres como estructura organizativa; no supongas que cada nombre corresponde a una subsección independiente del PDF o que “compilation” exige llamar a Keras.compile().

| Aspecto | Semilla | Adaptación del proyecto |
|---|---|---|
| Producto/mercado | Tomate, cebolla y papa, India | Canchán, Lima como objetivo |
| Frecuencia | Semanal | Diaria |
| Papa | 1.055 observaciones, 2003–2023, Farrukhabad | 4.286 observaciones válidas de Lima, según informe actual |
| Externas | Precipitación y temperatura de NASA POWER | Precios regionales, calendario y clima pendiente |
| Ubicación del clima | Vinculada a mercados | Zonas productoras documentadas |
| Imputación | Suavizado de Kalman | Método causal por decidir; no copiar suavizado con información posterior |
| Normalización | Min–max | Ajustar únicamente sobre entrenamiento, si el modelo la necesita |
| División | 90/10 | 80/20 cronológico por indicación docente |
| Modelos principales | NBEATSx y TransformerX | NBEATSx, GRU y XGBoost; referencias ingenuas |
| Métricas | RMSE, MAE, sMAPE, MASE, QL | MAE principal, RMSE y MASE; no QL sin cuantiles |

Precaución de lectura: LSTM y GRU sí pueden incorporar variables externas. No repetir como fundamento la afirmación contraria que aparece en la discusión del artículo.

## 3. Estado real de la preparación

Fuente de este resumen: `informe_preparacion_canchan.md` y `01_preparacion_canchan.ipynb` entregados por el usuario. Son resultados reportados por esos archivos; verificar la ejecución local antes de afirmar que se reprodujeron. El notebook importa funciones de `src/preparar_precios_canchan.py`; disponer solo del notebook no basta para reproducirlo.

### Archivos de origen

En el proyecto local, `data/raw` contiene:

- `mlima_precio_canchan.csv` — el nombre real comienza por **mlima**.
- `ayacucho_precio_canchan.csv`.
- `junin_precio_canchan.csv`.
- `huanuco_precio_canchan.csv`.

Los reportes compañeros `.xls` son HTML latin1. No son hojas Excel binarias. Los CSV regionales distinguen mayorista y minorista: se eligió mayorista. La metodología del promedio y establecimientos concretos siguen pendientes de documentación. No atribuir una URL institucional al contenido de los archivos sin evidencia.

### Auditoría realizada según el informe

- Fechas interpretadas explícitamente como día/mes/año.
- No se encontraron fechas duplicadas en los cuatro CSV.
- No se encontraron ceros ni precios negativos en las columnas auditadas.
- No se eliminaron extremos por IQR: se describieron únicamente.
- Junín: 571 cotizaciones en sacos de 100 kg, convertidas por equivalencia documentada de cada fecha, no por regla de año ni por magnitud.
- Junín, 2024-04-03: cotización 1.00 con unidad saco de 100 kg en el respaldo; conversión 0.01 S/kg. Se conserva y señala para cotejo. No corregir a 1.00 S/kg por conjetura ni eliminar sin evidencia.
- Ayacucho: cuatro discrepancias CSV/HTML quedaron en cuarentena como ausentes en la tabla integrada; originales conservados. Fechas: 2015-06-19, 2024-02-19, 2024-03-01 y 2024-03-08.
- Integración left join sobre fechas con objetivo Lima válido, sin exigir casos completos.
- Calendario y feriados generados con holidays para PE; versión reportada 0.107. Verificar versión instalada, cobertura histórica y categoría PUBLIC; no identificar automáticamente días no laborables o cierre de mercados.
- Aún no hay imputación, escalado, rezagos, ventanas supervisadas ni modelos entrenados.

### Cobertura sobre fechas de Lima

| Serie | Valores disponibles | Fechas Lima | Cobertura |
|---|---:|---:|---:|
| Lima | 4.286 | 4.286 | 100 % |
| Ayacucho | 1.257 | 4.286 | 29,33 % |
| Junín | 1.392 | 4.286 | 32,48 % |
| Huánuco | 1.669 | 4.286 | 38,94 % |

Las regiones publican intermitentemente, predominantemente lunes/miércoles/viernes; no está confirmado su calendario oficial. Ausencia no implica error. Exigir casos completos dejaría 976 observaciones y perdería 3.310 de Lima: no aplicar automáticamente.

Lima tiene 28 días sin registro en su intervalo. La tabla actual no es una cuadrícula diaria totalmente regular; esta diferencia importa al construir ventanas y al utilizar librerías de pronóstico.

### Hold-out conservado

| Conjunto | Filas | Inicio | Fin |
|---|---:|---|---|
| Train | 3.428 | 2015-01-02 | 2024-06-18 |
| Test | 858 | 2024-06-19 | 2026-10-24 |

80/20 de observaciones válidas de Lima; sin shuffle. No desplazar esta frontera después de ver resultados. Crear validación temporal **dentro de train**. No consultar repetidamente test para ajustar variables o hiperparámetros.

## 4. Aplicación de las cinco etapas

### Etapa 1 — Data Collection

**Hecho:** precios y respaldos, auditados según informe.

**Pendiente:** documentar fuente primaria, definición de promedio, mercado y publicación; resolver incidencias documentales. Identificar zonas productoras por fuentes oficiales y seleccionar ubicaciones meteorológicas justificadas. La producción total de papa puede servir como aproximación, pero no demuestra producción de Canchán ni destino hacia Lima.

Clima: NASA POWER es la fuente propuesta. Descargar coordenadas y periodos con precipitación y temperatura; conservar códigos, unidades, coordenadas, fecha de consulta y metadatos. Definir si se utiliza media, máxima y mínima antes de incorporarlas. No inventar ubicaciones ni tratar un punto como promedio de un departamento. No es obligatorio completar el clima para ejecutar la primera configuración de precios.

### Etapa 2 — Data Pre-processing

Reutilizar la preparación existente. Antes de entrenar:

1. Definir horizonte, momento del pronóstico y frecuencia de actualización.
2. Diseñar calendario diario regular cuando la librería lo requiera; conservar indicadores de observación y no convertir objetivos imputados en verdad de evaluación.
3. Definir disponibilidad temporal de precios regionales y meteorología. La alineación del mismo día no acredita disponibilidad antes del pronóstico.
4. Evaluar en train una imputación causal de precios externos, por ejemplo último valor conocido con antigüedad máxima justificada, indicador de faltante y días desde última cotización. No rellenar indefinidamente ni afirmar que una cotización arrastrada fue observada ese día.
5. No usar interpolación bilateral, backward fill ni suavizado que utilice futuro. No rellenar objetivos de test para medir errores contra valores sintéticos.
6. Construir rezagos y promedios móviles solo con pasado. Un horizonte de varios días nunca habilita usar precios regionales o clima reales de esos días futuros.
7. Ajustar escaladores/imputadores estadísticos con train de cada partición de validación. XGBoost no requiere escalado por defecto; redes pueden necesitarlo.
8. Ventanas de prueba pueden utilizar contexto histórico anterior al corte; sus objetivos deben quedar después del corte. Evitar que etiquetas de entrenamiento crucen la frontera de validación/test.

Documentar faltantes por segmento y longitud de huecos. No ocultar la cobertura regional escasa con un porcentaje posterior a imputación.

### Etapa 3 — Model Compilation

Interpretar como especificación reproducible: arquitectura, entradas, horizonte, pérdida, optimizador si aplica, regularización y presupuesto de ajuste.

Modelos acordados:

- Ingenuo de último valor.
- Ingenuo estacional semanal; justificar estacionalidad y conservarlo como referencia, no como garantía de buen desempeño.
- XGBoost con variables históricas tabulares; definir estrategia multihorizonte cuando corresponda.
- GRU pequeña con variables externas.
- NBEATSx, preferentemente en NeuralForecast.

No añadir TransformerX, TimeXer, LSTM u otros modelos en esta versión. Comprobar en la versión instalada cómo cada implementación acepta variables históricas, futuras y estáticas. Calendario futuro sí es conocido; clima y precios futuros observados no. No forzar entradas históricas dentro de campos de futuro conocido.

### Etapa 4 — Model Training

Configurar después de resolver horizonte y disponibilidad. Validación temporal interna, presupuesto de búsqueda comparable, parada temprana si corresponde y semillas registradas. Para redes, repetir con tres semillas como presupuesto inicial; no confundir variabilidad de semillas con incertidumbre temporal.

No copiar los hiperparámetros semanales del artículo a datos diarios. Registrar ventanas, batch, capas/bloques, neuronas, pérdida, optimizador, tiempo de entrenamiento, hardware y versiones. Medir costo real, no afirmar que una arquitectura es siempre más barata.

Comparaciones de entradas para XGBoost, GRU y NBEATSx:

- A: historial Lima + calendario.
- B: A + precios regionales históricos.
- C: B + meteorología histórica, cuando esté disponible.
- D opcional, solo si hay tiempo: A + meteorología, para separar su aporte sin precios regionales.

Mantener mismas fechas objetivo, horizonte y reglas de información disponible. No recortar cada configuración a un test diferente sin reportarlo y sin comparación común.

### Etapa 5 — Model Evaluation

Test reservado, configuración elegida con validación. Separar pronóstico con origen fijo de evaluación de origen móvil: no describirlos como equivalentes. Si se actualiza el modelo o información entre orígenes, documentar qué estaba disponible.

Reportar MAE en S/kg como métrica principal, RMSE y MASE con referencia y denominador definidos usando entrenamiento. Reportar por horizonte y periodo, más tiempo/costo de cómputo. No usar accuracy ni matriz de confusión. QL únicamente si se entrenan y evalúan cuantiles; fuera del alcance inicial.

Mostrar reales vs. predichos, errores y comparación A/B/C. No declarar mejora solo porque train y test tengan errores parecidos. No trasladar métricas de artículos con otras escalas como si fueran comparables. Si una variable o modelo no mejora, reportarlo: también responde la pregunta.

## 5. Organización de notebooks y entregables

Conservar `01_preparacion_canchan.ipynb`. Propuesta de continuación:

- `02_preprocesamiento_modelado.ipynb`: disponibilidad, frecuencia, faltantes, horizonte, validación y características.
- `03_configuracion_entrenamiento.ipynb`: especificación y entrenamiento reproducible.
- `04_evaluacion.ipynb`: evaluación final, comparaciones y gráficos.

Usar src para lógica reutilizable y Markdown para explicaciones. No llenar celdas de comentarios ni imprimir tablas completas. Mantener configuración y metadatos en archivos legibles.

Al continuar, indicar brevemente: etapa actual, evidencia disponible, bloqueo real y siguiente acción. No prometer que toda la metodología está completada. El artículo debe describir lo ejecutado, diferenciándolo de lo propuesto.

## 6. Primer encargo a Codex

Lee este archivo y el informe/notebook existente. Comprueba que estén los CSV, respaldos HTML y script src necesarios. Resume en una tabla el estado de las cinco etapas y señala discrepancias con el informe. Antes de modelar, presenta una propuesta breve de horizonte, disponibilidad de entradas y tratamiento causal de huecos, destacando la baja cobertura regional y los 28 días ausentes de Lima. No descargues clima ni entrenes todavía sin cerrar esas decisiones. No vuelvas a discutir ni ampliar todo el proyecto.
