# Plan de Reorganización – Proyecto md/

> **Estado:** PENDIENTE DE APROBACIÓN  
> Backup generado: `V-III/md_backup_20261017.zip` (287 MB, excluye `.venv`)  
> Reglas: mover, nunca borrar · actualizar rutas en scripts · generar MANIFEST.md al ejecutar

---

## Estructura propuesta

```
md/
├── data/
│   ├── raw/            # xlsx y xls originales, sin tocar jamás
│   ├── interim/        # CSV convertidos directamente desde xlsx (sin limpiar)
│   └── processed/      # CSV finales listos para análisis
├── src/                # scripts .py
├── notebooks/          # cuadernos .ipynb
├── analysis/           # ya existe — reportes, series y gráficos de la Fase 1
├── docs/               # artículo PDF y notas metodológicas
├── README.md
├── requirements.txt
└── .gitignore
```

---

## Tabla de movimientos: ruta actual → ruta nueva

### data/ – Archivos originales

| Ruta actual | Ruta nueva | Linaje / Notas |
|---|---|---|
| `data/SISAGRI.xlsx` | `data/raw/SISAGRI.xlsx` | Fuente primaria — NO modificar |
| `data/DATA_VBP.xlsx` | `data/raw/DATA_VBP.xlsx` | Fuente primaria — NO modificar |
| `data/SISAP.xlsx` | `data/raw/SISAP.xlsx` | Fuente primaria — NO modificar |
| `data/PRECIO_CHACRA.xlsx` | `data/raw/PRECIO_CHACRA.xlsx` | Fuente primaria — NO modificar |
| `data/reporte.xls` | `data/raw/reporte.xls` | Archivo HTML disfrazado de XLS; 0 bytes útiles; mover sin usar |
| `data/reporte.xlsx` | `data/raw/reporte.xlsx` | Resumen de un solo día; mover sin usar |
| `data/Unconfirmed 28075.crdownload` | `data/raw/Unconfirmed 28075.crdownload` | Descarga incompleta; conservar por trazabilidad |

### output/ – Linaje de CSV (de más crudo a más limpio)

| Ruta actual | Ruta nueva | Linaje (orden de generación) | ¿Conservar? |
|---|---|---|---|
| `output/SISAGRI.csv` | `data/interim/SISAGRI.csv` | 1️⃣ Convertido de `SISAGRI.xlsx` por `convert.py` — 4.4M filas | ✅ Sí |
| `output/DATA_VBP.csv` | `data/interim/DATA_VBP.csv` | 1️⃣ Convertido de `DATA_VBP.xlsx` por `convert.py` — 451K filas | ✅ Sí |
| `output/SISAP.csv` | `data/interim/SISAP.csv` | 1️⃣ Convertido de `SISAP.xlsx` por `convert.py` | ✅ Sí |
| `output/PRECIO_CHACRA.csv` | `data/interim/PRECIO_CHACRA.csv` | 1️⃣ Convertido de `PRECIO_CHACRA.xlsx` por `convert.py` | ✅ Sí |
| `output/SISAGRI_OTROS_CULTIVOS.csv` | `data/interim/SISAGRI_OTROS_CULTIVOS.csv` | 1️⃣ Convertido — otros cultivos, sin procesar | ✅ Sí |
| `output/SISAGRI_limpio.csv` | `data/interim/SISAGRI_limpio.csv` | 2️⃣ SISAGRI.csv → `clean_data.py` (strip espacios, quita nulos) | ✅ Sí |
| `output/DATA_VBP_limpio.csv` | `data/interim/DATA_VBP_limpio.csv` | 2️⃣ DATA_VBP.csv → `clean_data.py` | ✅ Sí |
| `output/SISAGRI_limpio_sin_papaya.csv` | `data/interim/SISAGRI_limpio_sin_papaya.csv` | 3️⃣ SISAGRI_limpio.csv → `clean_data.py --palabra PAPA` + `remove_product.py --eliminar PAPAYA` | ✅ Sí |
| `output/DATA_VBP_limpio_sin_papaya.csv` | `data/interim/DATA_VBP_limpio_sin_papaya.csv` | 3️⃣ DATA_VBP_limpio.csv → `remove_product.py --eliminar PAPAYA` | ✅ Sí |
| `output/SISAGRI_PAPA.csv` | `data/processed/SISAGRI_PAPA.csv` | 4️⃣ **Dataset principal.** SISAGRI_limpio_sin_papaya con todos los grupos de papa | ✅ Sí |
| `output/DATA_VBP_PAPA.csv` | `data/processed/DATA_VBP_PAPA.csv` | 4️⃣ Copia canónica de DATA_VBP_limpio_sin_papaya.csv | ✅ Sí |
| `output/PAPA_CANCHAN.csv` | `data/processed/PAPA_CANCHAN.csv` | 4️⃣ Subconjunto de SISAGRI_PAPA filtrado por `filter_canchan.py` | ✅ Sí |
| `output/SISAP.csv` | `data/processed/SISAP.csv` | 1️⃣ Datos de precios SISAP, sin transformar | ✅ Sí |

### Scripts

| Ruta actual | Ruta nueva | Notas |
|---|---|---|
| `convert.py` | `src/convert.py` | Actualizar ruta en imports del notebook |
| `clean_data.py` | `src/clean_data.py` | — |
| `filter_canchan.py` | `src/filter_canchan.py` | — |
| `remove_product.py` | `src/remove_product.py` | — |
| `analysis/audit.py` | `src/audit.py` | Actualizar `BASE = Path(__file__).resolve().parent.parent` |

### Notebooks y análisis

| Ruta actual | Ruta nueva | Notas |
|---|---|---|
| `convert.ipynb` | `notebooks/convert.ipynb` | Actualizar imports: `from src.convert import ...` |
| `analysis/` | `analysis/` | ✅ Ya en la ruta correcta — sin mover |

---

## Archivos nuevos a crear durante la reorganización

| Archivo | Descripción |
|---|---|
| `README.md` | Descripción del proyecto, estructura, cómo ejecutar cada script |
| `requirements.txt` | Lista de paquetes: pandas, numpy, scipy, statsmodels, matplotlib, openpyxl, python-calamine, tabulate |
| `.gitignore` | Incluir: `.venv/`, `__pycache__/`, `*.pyc`, `data/raw/*.xlsx`, `output/`, `*.zip` |
| `MANIFEST.md` | Mapeo antiguo → nuevo generado automáticamente al ejecutar la reorganización |

---

## Impacto en scripts (rutas a actualizar)

Tras mover los archivos, estas líneas de código necesitan actualización:

| Script | Cambio de ruta requerido |
|---|---|
| `src/convert.py` | `Path("data")` → `Path("data/raw")` ; `Path("output")` → `Path("data/interim")` |
| `src/clean_data.py` | Rutas de entrada/salida: `output/` → `data/interim/` o `data/processed/` |
| `src/filter_canchan.py` | `output/SISAGRI.csv` → `data/processed/SISAGRI_PAPA.csv` |
| `src/remove_product.py` | Rutas de `output/` actualizadas |
| `src/audit.py` | `OUT = BASE / "output"` → `OUT_INT = BASE / "data/interim"` ; `OUT_PRO = BASE / "data/processed"` |
| `notebooks/convert.ipynb` | `from convert import ...` → `sys.path.insert(0, '../src'); from convert import ...` |

---

## Procedimiento de ejecución (cuando apruebes)

1. Crear directorios: `data/raw/`, `data/interim/`, `data/processed/`, `src/`, `notebooks/`, `docs/`
2. Mover archivos según la tabla anterior (`mv`, nunca `cp` + `rm`)
3. Actualizar rutas en cada script
4. Ejecutar `src/convert.py` para verificar que corre
5. Ejecutar `src/audit.py` para verificar que corre
6. Generar `MANIFEST.md` con el mapeo antiguo → nuevo
7. Crear `README.md`, `requirements.txt` y `.gitignore`

---

> ⚠️ **DETENER aquí.** No ejecutar hasta recibir aprobación explícita del usuario.
