# Standard library imports for JSON output and OS-safe file paths
import json
from pathlib import Path
from typing import Any

# Third-party library for tabular CSV loading and profiling
import pandas as pd

# Project root resolved dynamically from this file's location (src/ingest.py -> project root)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Default read-only raw input directory and processed output path for the profile report
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_PROFILE_OUTPUT = PROJECT_ROOT / "data" / "processed" / "ingestion_profile.json"

# Central registry mapping logical table names to exact filenames and candidate primary keys
TABLE_REGISTRY: dict[str, dict[str, Any]] = {
    "orders": {
        "filename": "olist_orders_dataset.csv",
        "key_columns": ["order_id"],
    },
    "customers": {
        "filename": "olist_customers_dataset.csv",
        "key_columns": ["customer_id"],
    },
    "order_items": {
        "filename": "olist_order_items_dataset.csv",
        "key_columns": ["order_id", "order_item_id"],
    },
    "order_payments": {
        "filename": "olist_order_payments_dataset.csv",
        "key_columns": ["order_id", "payment_sequential"],
    },
    "order_reviews": {
        "filename": "olist_order_reviews_dataset.csv",
        "key_columns": ["review_id"],
    },
    "products": {
        "filename": "olist_products_dataset.csv",
        "key_columns": ["product_id"],
    },
    "sellers": {
        "filename": "olist_sellers_dataset.csv",
        "key_columns": ["seller_id"],
    },
    "geolocation": {
        "filename": "olist_geolocation_dataset.csv",
        "key_columns": ["geolocation_zip_code_prefix"],
    },
    "category_translation": {
        "filename": "product_category_name_translation.csv",
        "key_columns": ["product_category_name"],
    },
}


def validate_raw_files(raw_dir: Path) -> list[str]:
    """Verify all 9 required Olist CSVs exist and flag any unexpected stray CSVs."""
    # Fail fast if the raw data directory itself does not exist
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw data directory not found: {raw_dir}")

    # Collect the set of actual CSV filenames currently inside data/raw/
    actual_files = {file_path.name for file_path in raw_dir.glob("*.csv")}

    # Collect the set of 9 required filenames from our central registry
    expected_files = {meta["filename"] for meta in TABLE_REGISTRY.values()}

    # Compute missing files (required but absent) and stray files (present but not expected)
    missing_files = sorted(expected_files - actual_files)
    unexpected_files = sorted(actual_files - expected_files)

    # Stop immediately if any required source file is missing
    if missing_files:
        raise FileNotFoundError(
            f"Missing {len(missing_files)} required raw CSV(s) in {raw_dir}: {missing_files}"
        )

    # Return any unexpected CSVs so the caller can warn the engineer
    return unexpected_files


def profile_table(table_name: str, file_path: Path, key_columns: list[str]) -> dict[str, Any]:
    """Load one CSV and measure shape, dtypes, key uniqueness, and missing values."""
    # Read CSV with utf-8-sig to strip any hidden UTF-8 BOM on the first column header
    df = pd.read_csv(file_path, encoding="utf-8-sig")

    # Ensure every expected key column actually exists in the loaded CSV
    missing_keys = [col for col in key_columns if col not in df.columns]
    if missing_keys:
        raise ValueError(
            f"Table '{table_name}' is missing expected key column(s): {missing_keys}"
        )

    # Capture total row and column counts as native Python integers for JSON serialization
    row_count = int(len(df))
    col_count = int(len(df.columns))

    # Count rows where any part of the primary/composite key is missing (NULL)
    null_key_rows = int(df[key_columns].isna().any(axis=1).sum())

    # Count extra duplicate rows sharing an already-seen key combination
    duplicate_key_rows = int(df.duplicated(subset=key_columns, keep="first").sum())

    # A true primary key must have zero duplicate rows AND zero null key rows
    is_pk_unique = (duplicate_key_rows == 0) and (null_key_rows == 0)

    # Record each column's inferred data type as a string (compatible with Pandas 2.x and 3.x)
    dtypes = {col: str(dtype) for col, dtype in df.dtypes.items()}

    # Build a breakdown of only those columns that contain at least one missing value
    null_series = df.isna().sum()
    missing_columns: dict[str, dict[str, Any]] = {}
    for col, null_cnt in null_series.items():
        if int(null_cnt) > 0:
            missing_columns[col] = {
                "null_count": int(null_cnt),
                "null_pct": round(float(null_cnt) / row_count * 100.0, 2) if row_count > 0 else 0.0,
            }

    # Return a clean, JSON-serializable profiling dictionary for this table
    return {
        "table": table_name,
        "filename": file_path.name,
        "row_count": row_count,
        "col_count": col_count,
        "key_columns": key_columns,
        "null_key_rows": null_key_rows,
        "duplicate_key_rows": duplicate_key_rows,
        "is_pk_unique": is_pk_unique,
        "dtypes": dtypes,
        "missing_columns": missing_columns,
    }


def print_profile_report(profiles: list[dict[str, Any]]) -> None:
    """Print a compact summary table followed by per-table dtypes and missing-value details."""
    # Print summary table header with fixed-width alignment
    print("\n=== OLIST RAW DATA PROFILING SUMMARY ===")
    header = (
        f"{'Table':<22} | {'Rows':>10} | {'Cols':>4} | "
        f"{'Candidate Key':<30} | {'Dup Rows':>9} | {'PK Unique':<9} | {'Null Cols':>9}"
    )
    print(header)
    print("-" * len(header))

    # Print one compact audit row per table
    for p in profiles:
        key_str = ", ".join(p["key_columns"])
        pk_flag = "YES" if p["is_pk_unique"] else "NO"
        print(
            f"{p['table']:<22} | {p['row_count']:>10,} | {p['col_count']:>4} | "
            f"{key_str:<30} | {p['duplicate_key_rows']:>9,} | {pk_flag:<9} | {len(p['missing_columns']):>9}"
        )

    # Print detailed column types and missing-value counts for every table
    print("\n=== COLUMN TYPES & MISSING VALUES BY TABLE ===")
    for p in profiles:
        print(f"\n[{p['table']}] ({p['filename']})")
        # Format dtypes as compact "col: dtype" pairs
        dtype_pairs = ", ".join(f"{col}: {dtype}" for col, dtype in p["dtypes"].items())
        print(f"  Dtypes : {dtype_pairs}")

        # Show either exact missing-value counts or a clean "None" indicator
        if not p["missing_columns"]:
            print("  Nulls  : None")
        else:
            null_pairs = ", ".join(
                f"{col}={stats['null_count']:,} ({stats['null_pct']}%)"
                for col, stats in p["missing_columns"].items()
            )
            print(f"  Nulls  : {null_pairs}")


def run_ingestion_profile(
    raw_dir: Path = DEFAULT_RAW_DIR,
    output_path: Path = DEFAULT_PROFILE_OUTPUT,
) -> list[dict[str, Any]]:
    """Orchestrate file validation, 9-table profiling, console reporting, and JSON export."""
    # Step 1: Validate all 9 required CSVs exist and warn if stray files are present
    unexpected_files = validate_raw_files(raw_dir)
    print(f"[OK] All {len(TABLE_REGISTRY)} required Olist CSV files verified in: {raw_dir}")
    if unexpected_files:
        print(f"[WARN] Unexpected CSV file(s) detected and ignored: {unexpected_files}")

    # Step 2: Profile every table defined in TABLE_REGISTRY
    profiles: list[dict[str, Any]] = []
    for table_name, meta in TABLE_REGISTRY.items():
        csv_path = raw_dir / meta["filename"]
        profile = profile_table(
            table_name=table_name,
            file_path=csv_path,
            key_columns=meta["key_columns"],
        )
        profiles.append(profile)

    # Step 3: Print structured console audit report
    print_profile_report(profiles)

    # Step 4: Ensure output directory exists and save the profile artifact to data/processed/
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(profiles, f, indent=2)
    print(f"\n[SAVED] Ingestion profile written to: {output_path}")

    return profiles


if __name__ == "__main__":
    # Run the ingestion profiler when invoked as `python -m src.ingest`
    run_ingestion_profile()