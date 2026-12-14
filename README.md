## forecasting

7-day-ahead forecasting of the wholesale price of Canchán potatoes in Lima. The input is the previous 14 days of Lima prices, regional prices (Ayacucho, Junín, Huánuco), calendar features and weather (NASA POWER).

Models: persistence, ARIMAX, XGBoost, dedicated XGBoost and NBEATSx (3 seeds), evaluated on five input scenarios (A, B, C, Cp, Ct).

### Structure

| Path | Contents |
|---|---|
| `configs/modelado.json` | Hyperparameters, horizon, history length, seeds and validation folds |
| `data/raw` | Original price and weather data |
| `data/interim`, `data/processed` | Aligned dataset, train/test split, processed weather and predictions |
| `src/` | Data and model code |
| `notebooks/` | Notebooks 01–08 (preparation, weather, data, models, results) |
| `reports/` | Reports and result tables |

### Installation

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### Dataset

```bash
.venv/bin/python src/preparar_precios_canchan.py      # aligned daily prices, train/test split
.venv/bin/python src/descargar_clima_nasa_power.py    # download NASA POWER weather
.venv/bin/python src/procesar_clima_nasa_power.py     # daily regional weather
```

`src/datos_modelado.py` builds the input and output windows from these files.

### Training models

Using the settings in `configs/modelado.json`:

```bash
.venv/bin/python src/ejecutar_modelo.py arimax
.venv/bin/python src/ejecutar_modelo.py xgboost
.venv/bin/python src/ejecutar_modelo.py nbeatsx
.venv/bin/python src/ejecutar_modelo.py xgboost_dedicado
```

Predictions are saved to `data/processed/predicciones` and fit summaries to `reports/resultados`.

Sensitivity experiments: `.venv/bin/python src/experimentos.py imputacion | efecto_imputacion | escenarios | horizontes H L`.
