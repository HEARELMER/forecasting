import argparse
import sys
import time
from pathlib import Path
import pandas as pd


def remove_by_product(
    df: pd.DataFrame,
    exclude_term: str = "PAPAYA",
    product_col: str = "PRODUCTO",
    exact_match: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """
    Elimina todas las filas donde la columna de producto contenga o coincida con `exclude_term`.

    Parameters:
    - df: DataFrame de pandas a procesar.
    - exclude_term: Nombre o texto a eliminar (por defecto: 'PAPAYA').
    - product_col: Nombre de la columna de producto (por defecto: 'PRODUCTO').
    - exact_match: Si es True, solo elimina coincidencias exactas.
                   Si es False, elimina cualquier producto que contenga el término.
    """
    initial_rows = len(df)

    # Normalizar nombres de columnas
    df.columns = df.columns.str.strip()

    col_found = None
    for col in df.columns:
        if col.upper() == product_col.upper():
            col_found = col
            break

    if col_found is None:
        raise KeyError(
            f"No se encontró la columna '{product_col}'. Columnas disponibles: {list(df.columns)}"
        )

    # Identificar coincidencias de forma insensible a mayúsculas/minúsculas
    col_series = df[col_found].astype(str).str.strip()
    if exact_match:
        mask_to_remove = col_series.str.upper() == exclude_term.strip().upper()
    else:
        mask_to_remove = col_series.str.contains(exclude_term.strip(), case=False, na=False)

    removed_rows = int(mask_to_remove.sum())
    removed_products = sorted(list(col_series[mask_to_remove].unique()))

    df_filtered = df[~mask_to_remove].copy()
    final_rows = len(df_filtered)

    stats = {
        "initial_rows": initial_rows,
        "removed_rows": removed_rows,
        "final_rows": final_rows,
        "removed_products": removed_products,
        "remaining_products": sorted(list(df_filtered[col_found].astype(str).str.strip().unique())),
    }
    return df_filtered, stats


def remove_product_from_file(
    input_path: Path,
    output_path: Path | None = None,
    exclude_term: str = "PAPAYA",
    product_col: str = "PRODUCTO",
    exact_match: bool = False,
) -> Path:
    """Elimina las filas del producto especificado de un archivo CSV y guarda el resultado."""
    input_path = Path(input_path)
    if output_path is None:
        output_path = input_path.parent / f"{input_path.stem}_sin_{exclude_term.lower()}.csv"
    else:
        output_path = Path(output_path)

    print(f"\n[INFO] Procesando '{input_path.name}'...")
    t0 = time.time()
    df = pd.read_csv(input_path)
    print(f"  - Filas iniciales: {len(df):,} ({time.time() - t0:.2f}s)")

    df_filtered, stats = remove_by_product(
        df,
        exclude_term=exclude_term,
        product_col=product_col,
        exact_match=exact_match,
    )

    print(f"  - Término a eliminar: '{exclude_term}' (coincidencia {'exacta' if exact_match else 'parcial'})")
    print(f"  - Productos eliminados encontrados: {stats['removed_products']}")
    print(f"  - Filas eliminadas: {stats['removed_rows']:,}")
    print(f"  - Filas restantes: {stats['final_rows']:,}")

    t1 = time.time()
    df_filtered.to_csv(output_path, index=False)
    print(f"  [OK] Guardado en '{output_path.name}' en {time.time() - t1:.2f}s")
    return output_path


def main() -> None:
    if "ipykernel" in sys.modules or hasattr(sys, "ps1"):
        print("[MODO INTERACTIVO DETECTADO]")
        return

    parser = argparse.ArgumentParser(
        description="Eliminar registros por producto (ej: PAPAYA) de archivos CSV."
    )
    parser.add_argument(
        "--eliminar",
        "-e",
        type=str,
        default="PAPAYA",
        help="Nombre o término del producto a eliminar (por defecto: PAPAYA)",
    )
    parser.add_argument(
        "--exacto",
        action="store_true",
        help="Eliminar únicamente coincidencias exactas en vez de coincidencias parciales",
    )
    parser.add_argument(
        "--archivos",
        "-a",
        nargs="*",
        default=None,
        help="Rutas a los archivos CSV a procesar. Si no se indica, procesa DATA_VBP y SISAGRI en output/",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Sobrescribir los archivos de entrada con el resultado filtrado",
    )

    args = parser.parse_args()

    # Si no se pasan archivos específicos, buscar los archivos limpios o estándar en output/
    if args.archivos:
        target_files = [Path(f) for f in args.archivos]
    else:
        interim_dir = Path("data/interim")
        candidates = [
            interim_dir / "DATA_VBP_limpio.csv",
            interim_dir / "SISAGRI_limpio.csv",
        ]
        # Si no existen los limpios, usar los originales
        target_files = []
        for c in candidates:
            if c.exists():
                target_files.append(c)
            else:
                fallback = interim_dir / f"{c.stem.replace('_limpio', '')}.csv"
                if fallback.exists():
                    target_files.append(fallback)

    if not target_files:
        print("[AVISO] No se encontraron archivos para procesar en ./data/interim/")
        return

    for file_path in target_files:
        if file_path.exists():
            out_file = file_path if args.overwrite else None
            remove_product_from_file(
                file_path,
                output_path=out_file,
                exclude_term=args.eliminar,
                exact_match=args.exacto,
            )
        else:
            print(f"[AVISO] Archivo no encontrado: {file_path}")


if __name__ == "__main__":
    main()
