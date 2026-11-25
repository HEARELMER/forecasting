# Predicción del precio diario de papa Canchán (Lima)

Se evalúa si los precios de Ayacucho, Junín y Huánuco y el clima de sus zonas productoras mejoran el pronóstico del precio mayorista diario de Canchán en Lima (S/kg), con ARIMAX, XGBoost y NBEATSx frente a la persistencia.

## Diseño
- **Entrada:** 14 días (D−14…D−1). **Salida:** 7 precios de Lima (D…D+6). Del futuro solo se conoce el calendario.
- **Partición:** train 2015-01-02 a 2024-06-18; tramo final 2024-06-19 a 2026-10-24 (ya consultado, no es test independiente). Tres validaciones temporales dentro de train.
- **Imputación:** KNN (k = 10) solo en precios regionales, con vecinos anteriores y hasta el corte. Lima no se imputa.
- **Escenarios:** A Lima + calendario · B + precios regionales · C + clima · Cp + precipitación · Ct + temperatura.
- **Clima:** NASA POWER (`PRECTOTCORR`, `T2M`, `T2M_MAX`, `T2M_MIN`) en 30 distritos preseleccionados (10 celdas de grilla).

## Orden de ejecución
| Notebook | Contenido |
|---|---|
| `01_preparacion_canchan` | Auditoría y alineación de precios, calendario, división 80/20 |
| `data/select/zonas_productoras_2025` | Selección de distritos productores (SISAGRI 2025) |
| `02_clima_nasa_power` | Descarga y resumen del clima |
| `03_datos_modelado` | Imputación KNN y ventanas |
| `04_arimax`, `05_xgboost`, `06_nbeatsx` | Entrenamiento y evaluación |
| `07_resultados` | Comparación final |

La lógica está en `src/`; los parámetros, en `configs/modelado.json`. Los datos originales en `data/raw` no se modifican.

```bash
.venv/bin/python -m pip install -r requirements.txt
```
