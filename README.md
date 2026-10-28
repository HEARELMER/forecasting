# forecasting price potatoes canchan
papa  mercado mayorista de lima
papa mercado de region ayacucho, huanuco, junin
holidays

El PDF para presentación se genera con `src/generar_pdf_avance.py` en
`reports/presentacion/`; esa carpeta está excluida de Git. Los notebooks, resultados,
modelos y configuraciones del estudio sí forman parte del repositorio.

## NBEATSx: siete días con tres semillas

El [notebook 06](notebooks/06_nbeatsx.ipynb) documenta el primer experimento con
la clase oficial `neuralforecast.models.NBEATSx` 3.3.0. Se usa un bucle PyTorch
explícito sobre las ventanas auditadas, para conservar exactamente fechas y máscaras;
no se modifica la arquitectura ni se usa `NeuralForecast.fit`.

Historial de siete días y objetivos D+1…D+7, con último precio permitido D−1.
La red genera ocho pasos internos y descarta D, que no recibe etiqueta. Solo se
incorpora calendario como futuro conocido; regiones exclusivamente históricas.
Se comparan A/B con tres semillas en cada uno de los tres folds anteriores, frente
a XGBoost y persistencia. Escala por ventana calculada solo con historial conocido,
MAE en S/kg, máscaras explícitas, red pequeña y parada temprana. No se vuelve a evaluar test.

```bash
MPLCONFIGDIR=/tmp/canchan-matplotlib .venv/bin/python src/modelar_nbeatsx.py
```

[Informe](reports/nbeatsx_7d/informe.md), modelos/checkpoints en `models/nbeatsx_7d`,
predicciones/auditorías en `data/processed/nbeatsx_7d`. Cada grupo tiene tres modelos
finales reajustados; no se elige la mejor semilla. El ensamble se reporta aparte.
`REENTRENAR=True` reproduce todo desde el notebook; por defecto carga los artefactos.
Dependencias directas registradas en requirements; entorno ejecutado con PyTorch CPU.
Las cifras de validación son exploratorias y no garantizan mejora futura.

## Comparación de historiales con Lima y calendario

El [notebook 05](notebooks/05_comparacion_historiales.ipynb) compara historiales
de 7, 14, 30, 60 y 180 días para pronosticar siete días. Usa los mismos ejemplos
y tres validaciones temporales para todos, con profundidad 3 fija. Solo cambia
el pasado permitido a cada ejemplo y sus rezagos/resúmenes correspondientes.
Se conservan los resultados anteriores y no se vuelve a evaluar test.

```bash
MPLCONFIGDIR=/tmp/canchan-matplotlib .venv/bin/python src/comparar_historiales.py
```

El [informe](reports/historiales_7d/informe.md) distingue el error de validación
de los errores de prueba anteriores. La mejor configuración se reajusta con
todo train y se guarda en `models/historiales_7d`, con sus columnas. Predicciones
por fold en `data/processed/historiales_7d`; métricas y curvas en
`reports/historiales_7d`. El notebook carga los artefactos por defecto;
`REENTRENAR=True` reproduce la comparación, sin consultar prueba.

## Experimento actual: próximos siete días

El [notebook 04](notebooks/04_xgboost_7dias.ipynb) reduce el horizonte a siete
precios diarios y compara KNN con/sin Min–Max mediante tres validaciones temporales
expansivas dentro de train. Mantiene historial de 180 días, k=10 y solo XGBoost.
Min–Max afecta las distancias KNN; los precios permanecen en S/kg y XGBoost no se escala.
Los rangos usan solo información anterior y quedan congelados al corte de cada validación/test.

```bash
MPLCONFIGDIR=/tmp/canchan-matplotlib .venv/bin/python src/experimentar_xgboost_7d.py
```

La configuración se elige por MAE medio en tres folds, antes de evaluar el nuevo
experimento. Al haberse examinado previamente este mismo periodo de test, los resultados
se presentan como exploratorios. No se comparan directamente los promedios globales
de siete y noventa días. Las referencias sin aprendizaje incluyen persistencia y semanal.

[Informe de siete días](reports/xgboost_7d/informe.md), modelos en `models/xgboost_7d`
y datos/auditorías en `data/processed/xgboost_7d`. El notebook carga por defecto el
experimento ejecutado; `REENTRENAR=True` reproduce todo con los candidatos fijados.
Los artefactos y notebooks previos de 90 días se conservan y verifican con hashes.

## XGBoost: primer experimento a 90 días

El [notebook 03](notebooks/03_xgboost.ipynb) inspecciona el entrenamiento ejecutado
y sus resultados. Solo se entrena XGBoost, sin Min–Max ni clima. Se comparan
A (Lima + calendario), B (A + regiones) y una referencia de persistencia sin aprendizaje.

Se usa un modelo directo compartido entre horizontes, con horizonte/calendario futuro
como entradas y rezagos/resúmenes del historial de 180 días. La adaptación reduce las
3600 columnas a características explícitas. Se prueban profundidades 3/5, hasta 800
árboles y parada temprana por MAE exclusivamente en validación. La selección se congela
antes de consultar prueba. El refit final no usa test como eval_set.

```bash
MPLCONFIGDIR=/tmp/canchan-matplotlib .venv/bin/python src/modelar_xgboost.py
MPLCONFIGDIR=/tmp/canchan-matplotlib .venv/bin/python -m unittest discover -s tests -v
```

El [informe](reports/xgboost_90d/informe.md) incluye métricas MAE/RMSE/MASE,
comparación regional y gráficos. Resultados en `reports/xgboost_90d`; modelos UBJSON,
curvas de aprendizaje y columnas en `models/xgboost_90d`. El notebook carga estos
artefactos por defecto; `REENTRENAR=True` reproduce el experimento completo. Las
predicciones son de backtesting con origen móvil, no un pronóstico actualizado.
No ampliar la búsqueda basándose en el test ya evaluado.

Dependencias XGBoost/scikit-learn ya presentes, registradas en `requirements.txt`.
Implementación guiada por la [documentación oficial del estimador](https://xgboost.readthedocs.io/en/stable/python/sklearn_estimator.html).

## Continuación: KNN temporal y entradas a 90 días

El [segundo notebook](notebooks/02_preprocesamiento_modelado.ipynb) continúa la
preparación auditada con KNN causal, sin Min–Max ni entrenamiento de modelos.
El [informe](reports/informe_knn_90d.md) registra selección de k, cobertura y ventanas.
El primer notebook y sus archivos permanecen como evidencia de la etapa anterior.

Se conserva el corte 80/20; la validación interna comienza el 2022-08-01.
Se preparan 180 días de historial hasta D−1 y objetivos diarios D+1 a D+90,
con emisión al cierre de D y disponibilidad de publicaciones aún por verificar.
KNN utiliza únicamente precios originales de donantes anteriores; validación y test
congelan sus donantes en el entrenamiento correspondiente. El algoritmo se implementa
en NumPy para restringir los vecinos por fecha; no requiere paquetes nuevos.

```bash
MPLCONFIGDIR=/tmp/canchan-matplotlib .venv/bin/python src/preprocesamiento_knn.py
MPLCONFIGDIR=/tmp/canchan-matplotlib .venv/bin/python -m unittest discover -s tests -v
```

Salidas separadas en `data/processed/knn_90d`: diarios de desarrollo/final, auditoría
de vecinos, reconstrucción de validación, configuración con hashes y cuatro NPZ
(`train_interno`, `validacion`, `train_final`, `test`). Cada NPZ incluye secuencias,
tabla equivalente, calendario futuro, fechas, nombres y máscaras. Cargar con
`numpy.load(ruta, allow_pickle=False)`. Los NaN pendientes se conservan: las entradas
requieren adaptación a cada modelo antes de entrenar, y los objetivos ausentes
deben excluirse de pérdidas y métricas. Los feriados futuros son conocidos; los
precios regionales futuros no se incluyen.

`train_interno`/`validacion` sirven para el desarrollo; `train_final`/`test` para
el ajuste final y evaluación una vez congelado el diseño. Son alternativas de
preparación, no cuatro conjuntos que deban concatenarse. El test usa origen móvil:
el historial observado avanza con cada fecha, aunque los donantes KNN no se actualizan.

## Preparación diaria de Canchán y separación temporal 80/20

El entregable principal es [el notebook ejecutado](notebooks/01_preparacion_canchan.ipynb).
Incluye las nueve secciones de auditoría, preparación, cobertura y corte cronológico, sin
entrenamiento, imputación, escalado, rezagos ni horizonte. La lógica reutilizable está en
[src/preparar_precios_canchan.py](src/preparar_precios_canchan.py).

Se reutilizó `.venv`; `requirements.txt` registra las versiones usadas, incluida
`holidays==0.107`, ya disponible. No se instalaron paquetes. Ejecutar desde la raíz:

```bash
source .venv/bin/activate
export MPLCONFIGDIR=/tmp/canchan-matplotlib
export IPYTHONDIR=/tmp/canchan-ipython
python src/preparar_precios_canchan.py
python - <<'PY'
from pathlib import Path
import nbformat
from nbclient import NotebookClient
ruta = Path('notebooks/01_preparacion_canchan.ipynb')
notebook = nbformat.read(ruta, as_version=4)
NotebookClient(notebook, timeout=180, kernel_name='python3',
               resources={'metadata': {'path': str(Path.cwd())}}).execute()
nbformat.write(notebook, ruta)
PY
```

En Jupyter, seleccionar el kernel del entorno `.venv` y ejecutar todas las celdas en orden.
Los comandos usan el mismo entorno tanto para el script como para el kernel del notebook.
Los directorios temporales de configuración evitan escribir en el perfil del usuario.

Las salidas principales son:

- `data/interim/precios_canchan_diarios_alineados.csv`: observaciones de Lima con left join.
- `data/interim/cobertura_calendario_diario.csv`: calendario completo con indicadores de registro/precio.
- `data/interim/*_detalle_trazable.csv`, auditorías y `metadatos_preparacion.json`: evidencia y hashes raw.
- `data/processed/train.csv`, `test.csv` y `resumen_split.csv`: separación cronológica.
- [Informe de preparación](reports/informe_preparacion_canchan.md) y [gráfico de Lima](reports/figures/lima_train_test.png).

Lima usa el archivo real `mlima_precio_canchan.csv`. Los `.xls` compañeros son HTML;
verifican Canchán y documentan los sacos de 100 kg de Junín, convertidos por fecha a kg.
Cuatro valores de Ayacucho contradicen vacíos en el reporte y se conservan en el detalle,
pero quedan ausentes en la tabla integrada. El usuario confirmó precio mayorista y soles/kg
para Lima; el establecimiento concreto y la metodología del promedio siguen pendientes.

El corte usa 4.286 observaciones válidas de Lima: train 3.428 (2015-01-02 a 2024-06-18,
79,9813 %) y test 858 (2024-06-19 a 2026-10-24, 20,0187 %). No es una división de días
calendario. Los faltantes regionales se conservan. Las cotizaciones regionales del mismo día
se alinean para exploración; su disponibilidad simultánea no se ha confirmado. Antes de
modelar faltan horizonte, disponibilidad temporal y diseño de imputación/rezagos si procede.
