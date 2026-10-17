import argparse
import sys
import time
import unicodedata
from pathlib import Path
import pandas as pd


def remove_accents(text: str) -> str:
    """Elimina tildes y diacríticos para hacer búsquedas insensibles a acentos."""
    return "".join(
        c for c in unicodedata.normalize("NFD", str(text))
        if unicodedata.category(c) != "Mn"
    )


def filter_by_product(
    input_file: Path,
    output_file: Path,
    search_term: str = "PAPA CANCHAN",
    product_col: str = "PRODUCTO",
) -> pd.DataFrame:
    """
    Filtra un archivo CSV buscando registros que contengan `search_term` en la columna de producto
    (insensible a mayúsculas, minúsculas y tildes).
    """
    input_file = Path(input_file)
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    print(f"\n[INFO] Leyendo '{input_file.name}'...")
    t0 = time.time()
    df = pd.read_csv(input_file, low_memory=False)
    print(f"  - Filas cargadas: {len(df):,} ({time.time() - t0:.2f}s)")

    # Normalizar columnas
    df.columns = df.columns.str.strip()

    col_found = None
    for col in df.columns:
        if col.upper() == product_col.upper():
            col_found = col
            break

    if col_found is None:
        raise KeyError(
            f"No se encontró la columna '{product_col}'. Columnas: {list(df.columns)}"
        )

    # Limpiar espacios en valores de texto
    for col in df.columns:
        if df[col].dtype == "object" or str(df[col].dtype).startswith("str"):
            df[col] = df[col].astype(str).str.strip()

    # Búsqueda insensible a tildes y mayúsculas
    term_normalized = remove_accents(search_term).upper()
    col_normalized = df[col_found].apply(remove_accents).str.upper()

    mask = col_normalized.str.contains(term_normalized, na=False)
    df_filtered = df[mask].copy()

    # Si hay columnas numéricas clave como AÑO o MES con .0 por NaNs previos, formatear como enteros si procede
    for num_col in ["AÑO", "MES", "COD_UBIGEO", "COD_PRODUCTO"]:
        if num_col in df_filtered.columns:
            try:
                df_filtered[num_col] = pd.to_numeric(df_filtered[num_col], errors="coerce").fillna(0).astype(int)
            except Exception:
                pass

    print(f"  - Término buscado: '{search_term}' (sin distinción de tildes ni mayúsculas)")
    print(f"  - Registros encontrados: {len(df_filtered):,}")
    if len(df_filtered) > 0:
        unique_matches = df_filtered[col_found].unique().tolist()
        print(f"  - Valores exactos en columna '{col_found}': {unique_matches}")
        if "DEPARTAMENTO" in df_filtered.columns:
            deptos = df_filtered["DEPARTAMENTO"].unique().tolist()
            print(f"  - Departamentos presentes: {deptos}")
        if "AÑO" in df_filtered.columns:
            anios = f"{df_filtered['AÑO'].min()} - {df_filtered['AÑO'].max()}"
            print(f"  - Rango de años: {anios}")

    t1 = time.time()
    df_filtered.to_csv(output_file, index=False)
    print(f"  [OK] Guardado exitosamente en '{output_file.name}' ({len(df_filtered):,} filas) en {time.time() - t1:.2f}s")
    return df_filtered


def main() -> None:
    if "ipykernel" in sys.modules or hasattr(sys, "ps1"):
        print("[MODO INTERACTIVO DETECTADO]")
        return

    parser = argparse.ArgumentParser(
        description="Filtrar registros de PAPA CANCHAN en un nuevo archivo CSV."
    )
    parser.add_argument(
        "--producto",
        "-p",
        type=str,
        default="PAPA CANCHAN",
        help="Término del producto a buscar (por defecto: 'PAPA CANCHAN')",
    )
    parser.add_argument(
        "--input",
        "-i",
        type=Path,
        default=None,
        help="Ruta al archivo CSV de entrada (por defecto: output/SISAGRI.csv)",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="Ruta al archivo CSV de salida (por defecto: output/PAPA_CANCHAN.csv)",
    )

    args = parser.parse_args()

    # Seleccionar archivo de entrada
    if args.input:
        in_path = args.input
    else:
        # Priorizar SISAGRI_PAPA.csv o SISAGRI.csv
        candidates = [
            Path("data/processed/SISAGRI_PAPA.csv"),
            Path("data/interim/SISAGRI_limpio.csv"),
            Path("data/interim/SISAGRI.csv"),
        ]
        in_path = next((c for c in candidates if c.exists()), None)
        if in_path is None:
            sys.exit("[ERROR] No se encontró el archivo de datos SISAGRI en data/processed/ ni data/interim/.")

    # Nombre de salida
    if args.output:
        out_path = args.output
    else:
        safe_name = remove_accents(args.producto).strip().replace(" ", "_").upper()
        out_path = Path("data/processed") / f"{safe_name}.csv"

    filter_by_product(
        input_file=in_path,
        output_file=out_path,
        search_term=args.producto,
    )


if __name__ == "__main__":
    main()
