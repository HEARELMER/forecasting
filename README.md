# Predicción del precio diario de papa Canchán (Lima)

Se evalúa si los precios de Ayacucho, Junín y Huánuco y el clima de sus zonas productoras mejoran el pronóstico del precio mayorista diario de Canchán en Lima (S/kg), con ARIMAX, XGBoost y NBEATSx frente a la persistencia.

## Diseño
- **Entrada:** 14 días (D−14…D−1). **Salida:** 7 precios de Lima (D…D+6). Del futuro solo se conoce el calendario.
- **Partición:** train 2015-01-02 a 2024-06-18; tramo final 2024-06-19 a 2026-10-24 (ya consultado, no es test independiente). Tres validaciones temporales dentro de train.
- **Atípicos:** 11 precios regionales se pasan a faltante con una regla causal (razón con Lima y desvío frente a los vecinos); `data/raw` no se modifica.
- **Imputación:** último valor observado (causal) solo en precios regionales, más los días desde la última observación. Lima no se imputa. KNN y Kalman quedan como opciones en la configuración (`imputacion`); KNN reconstruye 2 a 4 veces peor.
- **Escenarios:** A Lima + calendario · B + precios regionales · C + clima · Cp + precipitación · Ct + temperatura.
- **Clima:** NASA POWER (`PRECTOTCORR`, `T2M`, `T2M_MAX`, `T2M_MIN`) en 30 distritos preseleccionados (10 celdas de grilla).

## Orden de ejecución
| Notebook | Contenido |
|---|---|
| `01_preparacion_canchan` | Auditoría y alineación de precios, calendario, división 80/20 |
| `data/select/zonas_productoras_2025` | Selección de distritos productores (SISAGRI 2025) |
| `02_clima_nasa_power` | Descarga y resumen del clima |
| `03_datos_modelado` | Imputación y ventanas |
| `04_arimax`, `05_xgboost`, `06_nbeatsx`, `08_xgboost_dedicado` | Entrenamiento y evaluación |
| `07_resultados` | Comparación final (tabla del artículo) |

La lógica está en `src/`; los parámetros, en `configs/modelado.json`. Los datos originales en `data/raw` no se modifican.

## Resultados y experimentos
- Informe completo para redactar el artículo: [`reports/informe_modelado.md`](reports/informe_modelado.md).
- Experimentos de sensibilidad reproducibles (imputación, horizontes de 15 y 30 días, historiales de 28 y 56 días): `src/experimentos.py`, con salidas en `reports/resultados/experimentos/`.
- Resultado principal: ningún escenario con variables regionales o climáticas mejora de forma significativa a la persistencia; el XGBoost dedicado por día es el que queda de forma más consistente por debajo.

```bash
.venv/bin/python -m pip install -r requirements.txt
```
