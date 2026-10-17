import argparse
import sys
import time
from pathlib import Path
import pandas as pd


def get_excel_engine() -> str:
    """Return 'calamine' if available for high performance, else fallback to 'openpyxl'."""
    try:
        import python_calamine  # noqa: F401
        return "calamine"
    except ImportError:
        return "openpyxl"


def sanitize_filename(name: str) -> str:
    """Remove or replace characters that are invalid in file names."""
    safe = "".join(c if c not in '<>:"/\\|?*' else "_" for c in name).strip()
    return safe or "sheet"


def is_continuation_sheet(df_raw: pd.DataFrame) -> bool:
    """
    Check if a sheet appears to be an Excel row-limit continuation sheet
    (e.g., first row is all NaN and column names are Unnamed or default integers).
    """
    if df_raw.empty:
        return False
    first_row = df_raw.iloc[0]
    return first_row.isna().all()


def convert_xlsx_to_csv(
    input_file: Path,
    output_dir: Path,
    merge_partitions: bool = True,
    engine: str | None = None,
) -> list[Path]:
    """
    Convert every worksheet in *input_file* to CSV file(s).

    Parameters:
    - input_file: Path to the .xlsx file.
    - output_dir: Directory where CSV files will be saved.
    - merge_partitions: If True and the workbook contains sheets that are continuations
      of a partitioned table (like in SISAGRI.xlsx due to Excel's 1,048,576 row limit),
      merges them into a single consolidated CSV.
    - engine: 'calamine' or 'openpyxl'. If None, auto-detected.
    """
    input_file = Path(input_file)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if engine is None:
        engine = get_excel_engine()

    print(f"\n[INFO] Procesando '{input_file.name}' con motor '{engine}'...")
    start_time = time.time()

    workbook = pd.ExcelFile(input_file, engine=engine)
    sheet_names = workbook.sheet_names
    num_sheets = len(sheet_names)
    created_files: list[Path] = []

    # Detect if this workbook has partitioned continuation sheets (e.g. SISAGRI)
    is_partitioned = False
    if merge_partitions and num_sheets > 1:
        first_sheet_df = pd.read_excel(workbook, sheet_name=sheet_names[0], nrows=2)
        second_sheet_df = pd.read_excel(workbook, sheet_name=sheet_names[1], header=None, nrows=2)
        if len(first_sheet_df.columns) == len(second_sheet_df.columns) and is_continuation_sheet(second_sheet_df):
            is_partitioned = True

    if is_partitioned:
        out_csv = output_dir / f"{input_file.stem}.csv"
        print(f"  [DETECCIÓN] El archivo contiene {num_sheets} hojas particionadas por el límite de filas de Excel.")
        print(f"  [CONSOLIDANDO] Uniendo hojas en un solo archivo: '{out_csv.name}'...")

        total_rows = 0
        columns = None

        for idx, sheet_name in enumerate(sheet_names):
            t0 = time.time()
            if idx == 0:
                df = pd.read_excel(workbook, sheet_name=sheet_name)
                columns = df.columns
                # Write with header
                df.to_csv(out_csv, mode="w", index=False)
                rows = len(df)
            else:
                df = pd.read_excel(workbook, sheet_name=sheet_name, header=None)
                # Drop leading all-NaN rows
                df = df.dropna(how="all")
                df.columns = columns
                # Append without header
                df.to_csv(out_csv, mode="a", index=False, header=False)
                rows = len(df)

            total_rows += rows
            print(f"    - Hoja '{sheet_name}' procesada ({rows:,} filas) en {time.time() - t0:.1f}s")

        print(f"  [COMPLETADO] Generado '{out_csv.name}' con un total de {total_rows:,} filas.")
        created_files.append(out_csv)

    else:
        # Process each sheet individually
        for sheet_name in sheet_names:
            t0 = time.time()
            safe_name = sanitize_filename(sheet_name)

            # Avoid file overwriting across workbooks
            if num_sheets == 1:
                out_name = f"{input_file.stem}.csv"
            else:
                out_name = f"{input_file.stem}_{safe_name}.csv"

            out_csv = output_dir / out_name
            print(f"  - Leyendo hoja '{sheet_name}'...")
            data = pd.read_excel(workbook, sheet_name=sheet_name)
            data.to_csv(out_csv, index=False)
            print(f"    -> Exportado a '{out_csv.name}' ({len(data):,} filas) en {time.time() - t0:.1f}s")
            created_files.append(out_csv)

    elapsed = time.time() - start_time
    print(f"[OK] Finalizado '{input_file.name}' en {elapsed:.1f}s")
    return created_files


def convert_all_in_dir(
    data_dir: Path,
    output_dir: Path,
    merge_partitions: bool = True,
    engine: str | None = None,
) -> list[Path]:
    """Convert all .xlsx files found in data_dir into CSVs in output_dir."""
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    xlsx_files = sorted(data_dir.glob("*.xlsx"))

    if not xlsx_files:
        print(f"[AVISO] No se encontraron archivos .xlsx en {data_dir.resolve()}")
        return []

    print(f"Se encontraron {len(xlsx_files)} archivo(s) Excel en '{data_dir}':")
    for f in xlsx_files:
        print(f" - {f.name} ({f.stat().st_size / (1024 * 1024):.2f} MB)")

    all_created = []
    total_start = time.time()
    for xlsx_file in xlsx_files:
        created = convert_xlsx_to_csv(
            xlsx_file,
            output_dir,
            merge_partitions=merge_partitions,
            engine=engine,
        )
        all_created.extend(created)

    total_time = time.time() - total_start
    print(f"\n==========================================")
    print(f"[ÉXITO] {len(all_created)} archivo(s) CSV generados en {total_time:.1f}s en '{output_dir}'.")
    return all_created


def main() -> None:
    if "ipykernel" in sys.modules or hasattr(sys, "ps1"):
        print("[MODO NOTEBOOK DETECTADO] Ejecutando conversión automática de ./data/raw -> ./data/interim")
        convert_all_in_dir(Path("data/raw"), Path("data/interim"))
        return

    parser = argparse.ArgumentParser(description="Convertir archivos XLSX a CSV de forma rápida y sin colisiones.")
    parser.add_argument(
        "input_path",
        type=Path,
        nargs="?",
        default=Path("data/raw"),
        help="Ruta a un archivo .xlsx o a una carpeta con archivos .xlsx (por defecto: ./data/raw)",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=Path("data/interim"),
        help="Directorio donde se guardarán los archivos CSV (por defecto: ./data/interim)",
    )
    parser.add_argument(
        "--no-merge",
        action="store_true",
        help="Desactivar la unión automática de hojas particionadas por el límite de Excel",
    )
    parser.add_argument(
        "--engine",
        choices=["calamine", "openpyxl"],
        default=None,
        help="Motor para leer Excel (calamine es ultra rápido; openpyxl es el estándar)",
    )

    args = parser.parse_args()

    if args.input_path.is_file():
        convert_xlsx_to_csv(
            args.input_path,
            args.output_dir,
            merge_partitions=not args.no_merge,
            engine=args.engine,
        )
    elif args.input_path.is_dir():
        convert_all_in_dir(
            args.input_path,
            args.output_dir,
            merge_partitions=not args.no_merge,
            engine=args.engine,
        )
    else:
        parser.error(f"La ruta especificada no existe: {args.input_path}")


if __name__ == "__main__":
    main()
