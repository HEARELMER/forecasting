import argparse
import sys
import time
from pathlib import Path
import pandas as pd


def clean_dataframe(
    df: pd.DataFrame,
    keyword: str | None = None,
    product_col: str = "PRODUCTO",
) -> tuple[pd.DataFrame, dict]:
    """
    Limpia un DataFrame de datos agrícolas:
    1. Quita espacios en blanco al inicio y final de los nombres de las columnas (strip).
    2. Quita espacios en blanco al inicio y final de todas las columnas de texto.
    3. Elimina filas donde la columna de producto esté vacía, nula (NaN) o solo tenga espacios.
    4. Si se especifica una palabra clave (keyword), elimina todas las filas que NO contengan
       dicha palabra en la columna de producto (búsqueda insensible a mayúsculas/minúsculas).
    """
    initial_rows = len(df)
    
    # 1. Limpieza de nombres de columnas
    df.columns = df.columns.str.strip()

    # Identificar la columna de producto de forma flexible
    col_found = None
    for col in df.columns:
        if col.upper() == product_col.upper():
            col_found = col
            break

    if col_found is None:
        raise KeyError(
            f"No se encontró la columna '{product_col}'. Columnas disponibles: {list(df.columns)}"
        )

    # 2. Limpieza de espacios en todas las columnas de texto
    for col in df.columns:
        if df[col].dtype == "object" or str(df[col].dtype).startswith("str") or str(df[col].dtype) == "string":
            df[col] = df[col].astype(str).str.strip()

    # 3. Eliminar filas donde el producto sea nulo o vacío
    mask_valid = (
        df[col_found].notna() &
        (df[col_found] != "") &
        (df[col_found].str.lower() != "nan") &
        (df[col_found].str.lower() != "none")
    )
    df_cleaned = df[mask_valid].copy()
    rows_after_nulls = len(df_cleaned)

    # 4. Filtro por palabra clave (opcional)
    if keyword and keyword.strip():
        kw = keyword.strip()
        mask_keyword = df_cleaned[col_found].str.contains(kw, case=False, na=False)
        df_cleaned = df_cleaned[mask_keyword].copy()

    final_rows = len(df_cleaned)

    stats = {
        "initial_rows": initial_rows,
        "rows_after_nulls": rows_after_nulls,
        "final_rows": final_rows,
        "dropped_rows": initial_rows - final_rows,
    }
    return df_cleaned, stats


def clean_file(
    input_path: Path,
    output_path: Path | None = None,
    keyword: str | None = None,
    product_col: str = "PRODUCTO",
) -> Path:
    """Limpia un archivo CSV y guarda el resultado."""
    input_path = Path(input_path)
    if output_path is None:
        output_path = input_path.parent / f"{input_path.stem}_limpio.csv"
    else:
        output_path = Path(output_path)

    print(f"\n[INFO] Leyendo '{input_path.name}'...")
    t0 = time.time()
    df = pd.read_csv(input_path)
    print(f"  - Filas originales: {len(df):,} ({time.time() - t0:.2f}s)")

    df_clean, stats = clean_dataframe(df, keyword=keyword, product_col=product_col)

    if keyword:
        print(f"  - Filtrando solo productos que contengan: '{keyword}'")

    print(f"  - Filas resultantes: {stats['final_rows']:,} (Eliminadas: {stats['dropped_rows']:,})")
    print(f"  - Guardando en '{output_path.name}'...")
    t1 = time.time()
    df_clean.to_csv(output_path, index=False)
    print(f"[OK] Guardado exitosamente en {time.time() - t1:.2f}s.")
    return output_path


def main() -> None:
    if "ipykernel" in sys.modules or hasattr(sys, "ps1"):
        print("[MODO INTERACTIVO DETECTADO]")
        return

    parser = argparse.ArgumentParser(
        description="Limpieza y filtrado de datos para DATA_VBP.csv y SISAGRI.csv"
    )
    parser.add_argument(
        "--palabra",
        "-p",
        type=str,
        default=None,
        help="Palabra que debe contener la columna PRODUCTO (ej: ARROZ, MAIZ, etc.). Si no se pasa, limpia espacios y nulos.",
    )
    parser.add_argument(
        "--dir",
        type=Path,
        default=Path("data/interim"),
        help="Directorio donde se encuentran los archivos CSV (por defecto: ./data/interim)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Sobrescribir los archivos originales en vez de generar archivos *_limpio.csv",
    )

    args = parser.parse_args()

    files_to_clean = ["DATA_VBP.csv", "SISAGRI.csv"]
    for filename in files_to_clean:
        file_path = args.dir / filename
        if file_path.exists():
            out_file = file_path if args.overwrite else args.dir / f"{file_path.stem}_limpio.csv"
            clean_file(file_path, output_path=out_file, keyword=args.palabra)
        else:
            print(f"[AVISO] No se encontró el archivo '{file_path}'.")


if __name__ == "__main__":
    main()
