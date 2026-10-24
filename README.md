# forecasting price potatoes canchan
papa  mercado mayorista de lima
papa mercado de region ayacucho, huanuco, junin
holidays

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
