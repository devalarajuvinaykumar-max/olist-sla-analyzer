"""Stage 3: DuckDB relational join and cleaning pipeline at the order-item grain."""

# Standard library imports for OS-safe paths and type hints
from pathlib import Path
from typing import Any

# Third-party analytical SQL engine for fast, memory-safe relational joins
import duckdb

# Reuse the central project paths and validated table registry from Stage 2
from src.ingest import DEFAULT_RAW_DIR, PROJECT_ROOT, TABLE_REGISTRY, validate_raw_files

# Output path for the cleaned, unified order-item Parquet dataset
DEFAULT_CLEAN_OUTPUT = PROJECT_ROOT / "data" / "processed" / "olist_order_items_clean.parquet"


def _csv_path_map(raw_dir: Path) -> dict[str, str]:
    """Return a dict mapping logical table names to POSIX-formatted CSV file paths."""
    # DuckDB SQL handles forward slashes cleanly on Windows without escape issues
    return {
        table_name: (raw_dir / meta["filename"]).resolve().as_posix()
        for table_name, meta in TABLE_REGISTRY.items()
    }


def _build_transform_sql(paths: dict[str, str]) -> str:
    """Build the multi-CTE DuckDB SQL query uniting all 9 Olist CSVs at order-item grain."""
    # Every CTE collapses its source table to a strictly unique join key to prevent fan-out
    return f"""
    WITH raw_orders AS (
        -- Read raw orders and explicitly cast all date columns to TIMESTAMP
        SELECT
            order_id,
            customer_id,
            order_status,
            CAST(order_purchase_timestamp AS TIMESTAMP) AS order_purchase_timestamp,
            CAST(order_approved_at AS TIMESTAMP) AS order_approved_at,
            CAST(order_delivered_carrier_date AS TIMESTAMP) AS order_delivered_carrier_date,
            CAST(order_delivered_customer_date AS TIMESTAMP) AS order_delivered_customer_date,
            CAST(order_estimated_delivery_date AS TIMESTAMP) AS order_estimated_delivery_date
        FROM read_csv('{paths["orders"]}', header = true, auto_detect = true)
    ),

    clean_orders AS (
        -- Keep only completed deliveries with non-null, chronologically valid timestamps
        -- Grain: 1 row per order_id
        SELECT *
        FROM raw_orders
        WHERE order_status = 'delivered'
          AND order_purchase_timestamp IS NOT NULL
          AND order_delivered_carrier_date IS NOT NULL
          AND order_delivered_customer_date IS NOT NULL
          AND order_estimated_delivery_date IS NOT NULL
          AND order_delivered_carrier_date >= order_purchase_timestamp
          AND order_delivered_customer_date >= order_delivered_carrier_date
    ),

    payments_agg AS (
        -- Collapse split payments (e.g., voucher + credit card) to 1 row per order_id
        SELECT
            order_id,
            ROUND(SUM(CAST(payment_value AS DOUBLE)), 2) AS order_payment_total,
            COUNT(*) AS order_payment_count,
            MAX(CAST(payment_installments AS INTEGER)) AS max_payment_installments,
            -- Pick the payment method contributing the largest share of the order value
            arg_max(payment_type, CAST(payment_value AS DOUBLE)) AS primary_payment_type
        FROM read_csv('{paths["order_payments"]}', header = true, auto_detect = true)
        GROUP BY order_id
    ),

    reviews_agg AS (
        -- Collapse duplicate/multi-review order records to 1 row per order_id
        SELECT
            order_id,
            ROUND(AVG(CAST(review_score AS DOUBLE)), 2) AS avg_review_score,
            COUNT(*) AS review_count
        FROM read_csv('{paths["order_reviews"]}', header = true, auto_detect = true)
        GROUP BY order_id
    ),

    geo_clean AS (
        -- Remove non-Brazil GPS outliers and collapse 1M+ zip pings to 1 median point per 5-digit zip
        SELECT
            LPAD(CAST(geolocation_zip_code_prefix AS VARCHAR), 5, '0') AS zip_code_prefix,
            MEDIAN(CAST(geolocation_lat AS DOUBLE)) AS lat,
            MEDIAN(CAST(geolocation_lng AS DOUBLE)) AS lng
        FROM read_csv('{paths["geolocation"]}', header = true, auto_detect = true)
        WHERE CAST(geolocation_lat AS DOUBLE) BETWEEN -35.0 AND 6.0
          AND CAST(geolocation_lng AS DOUBLE) BETWEEN -75.0 AND -30.0
        GROUP BY 1
    ),

    customers_clean AS (
        -- Zero-pad customer zip prefixes to 5 characters so leading zeros match geo_clean
        -- Grain: 1 row per customer_id
        SELECT
            customer_id,
            customer_unique_id,
            LPAD(CAST(customer_zip_code_prefix AS VARCHAR), 5, '0') AS customer_zip_code_prefix,
            customer_city,
            customer_state
        FROM read_csv('{paths["customers"]}', header = true, auto_detect = true)
    ),

    sellers_clean AS (
        -- Zero-pad seller zip prefixes to 5 characters so leading zeros match geo_clean
        -- Grain: 1 row per seller_id
        SELECT
            seller_id,
            LPAD(CAST(seller_zip_code_prefix AS VARCHAR), 5, '0') AS seller_zip_code_prefix,
            seller_city,
            seller_state
        FROM read_csv('{paths["sellers"]}', header = true, auto_detect = true)
    ),

    products_clean AS (
        -- Join Portuguese product categories to English translations (1 row per product_id)
        SELECT
            p.product_id,
            COALESCE(p.product_category_name, 'unknown') AS product_category_name_pt,
            COALESCE(
                ct.product_category_name_english,
                p.product_category_name,
                'unknown'
            ) AS product_category_name_english,
            CAST(p.product_weight_g AS DOUBLE) AS product_weight_g,
            CAST(p.product_length_cm AS DOUBLE) AS product_length_cm,
            CAST(p.product_height_cm AS DOUBLE) AS product_height_cm,
            CAST(p.product_width_cm AS DOUBLE) AS product_width_cm
        FROM read_csv('{paths["products"]}', header = true, auto_detect = true) AS p
        LEFT JOIN read_csv('{paths["category_translation"]}', header = true, auto_detect = true) AS ct
            ON p.product_category_name = ct.product_category_name
    ),

    order_items_raw AS (
        -- Base fact table: 1 row per (order_id, order_item_id)
        SELECT
            order_id,
            CAST(order_item_id AS INTEGER) AS order_item_id,
            product_id,
            seller_id,
            CAST(shipping_limit_date AS TIMESTAMP) AS shipping_limit_date,
            CAST(price AS DOUBLE) AS price,
            CAST(freight_value AS DOUBLE) AS freight_value
        FROM read_csv('{paths["order_items"]}', header = true, auto_detect = true)
    )

    -- Final assembly: INNER JOIN clean_orders to enforce delivered/valid scope,
    -- then LEFT JOIN all unique lookup tables so zero rows are duplicated or silently dropped
    SELECT
        oi.order_id,
        oi.order_item_id,
        o.customer_id,
        c.customer_unique_id,
        oi.product_id,
        oi.seller_id,
        o.order_status,

        -- Order lifecycle timestamps
        o.order_purchase_timestamp,
        o.order_approved_at,
        oi.shipping_limit_date,
        o.order_delivered_carrier_date,
        o.order_delivered_customer_date,
        o.order_estimated_delivery_date,

        -- Item-level economics and product dimensions
        oi.price,
        oi.freight_value,
        p.product_category_name_pt,
        p.product_category_name_english,
        p.product_weight_g,
        p.product_length_cm,
        p.product_height_cm,
        p.product_width_cm,

        -- Order-level aggregated payment & review context (clearly prefixed to prevent double-summing)
        pay.order_payment_total,
        pay.order_payment_count,
        pay.max_payment_installments,
        pay.primary_payment_type,
        rev.avg_review_score,
        rev.review_count,

        -- Customer & seller geography with median GPS coordinates
        c.customer_zip_code_prefix,
        c.customer_city,
        c.customer_state,
        c_geo.lat AS customer_lat,
        c_geo.lng AS customer_lng,
        s.seller_zip_code_prefix,
        s.seller_city,
        s.seller_state,
        s_geo.lat AS seller_lat,
        s_geo.lng AS seller_lng
    FROM order_items_raw AS oi
    INNER JOIN clean_orders AS o
        ON oi.order_id = o.order_id
    LEFT JOIN customers_clean AS c
        ON o.customer_id = c.customer_id
    LEFT JOIN sellers_clean AS s
        ON oi.seller_id = s.seller_id
    LEFT JOIN products_clean AS p
        ON oi.product_id = p.product_id
    LEFT JOIN payments_agg AS pay
        ON o.order_id = pay.order_id
    LEFT JOIN reviews_agg AS rev
        ON o.order_id = rev.order_id
    LEFT JOIN geo_clean AS c_geo
        ON c.customer_zip_code_prefix = c_geo.zip_code_prefix
    LEFT JOIN geo_clean AS s_geo
        ON s.seller_zip_code_prefix = s_geo.zip_code_prefix
    """


def _collect_cleaning_funnel(con: duckdb.DuckDBPyConnection, paths: dict[str, str]) -> dict[str, int]:
    """Measure exact order-item row counts at each cleaning gate for full audit transparency."""
    funnel_sql = f"""
    SELECT
        COUNT(*) AS raw_order_items,
        SUM(CASE WHEN o.order_status != 'delivered' THEN 1 ELSE 0 END) AS dropped_non_delivered,
        SUM(CASE WHEN o.order_status = 'delivered' THEN 1 ELSE 0 END) AS delivered_order_items,
        SUM(
            CASE
                WHEN o.order_status = 'delivered'
                 AND (
                     o.order_purchase_timestamp IS NULL
                     OR o.order_delivered_carrier_date IS NULL
                     OR o.order_delivered_customer_date IS NULL
                     OR o.order_estimated_delivery_date IS NULL
                 )
                THEN 1 ELSE 0
            END
        ) AS dropped_missing_timestamps,
        SUM(
            CASE
                WHEN o.order_status = 'delivered'
                 AND o.order_purchase_timestamp IS NOT NULL
                 AND o.order_delivered_carrier_date IS NOT NULL
                 AND o.order_delivered_customer_date IS NOT NULL
                 AND o.order_estimated_delivery_date IS NOT NULL
                 AND (
                     CAST(o.order_delivered_carrier_date AS TIMESTAMP) < CAST(o.order_purchase_timestamp AS TIMESTAMP)
                     OR CAST(o.order_delivered_customer_date AS TIMESTAMP) < CAST(o.order_delivered_carrier_date AS TIMESTAMP)
                 )
                THEN 1 ELSE 0
            END
        ) AS dropped_corrupt_date_sequence
    FROM read_csv('{paths["order_items"]}', header = true, auto_detect = true) AS oi
    INNER JOIN read_csv('{paths["orders"]}', header = true, auto_detect = true) AS o
        ON oi.order_id = o.order_id
    """
    row = con.execute(funnel_sql).fetchone()
    return {
        "raw_order_items": int(row[0]),
        "dropped_non_delivered": int(row[1]),
        "delivered_order_items": int(row[2]),
        "dropped_missing_timestamps": int(row[3]),
        "dropped_corrupt_date_sequence": int(row[4]),
    }


def run_transform(
    raw_dir: Path = DEFAULT_RAW_DIR,
    output_path: Path = DEFAULT_CLEAN_OUTPUT,
) -> dict[str, Any]:
    """Execute the 9-table DuckDB transformation, enforce zero fan-out, and export Parquet."""
    # Step 1: Fail fast if any of the 9 raw CSVs is missing
    validate_raw_files(raw_dir)
    paths = _csv_path_map(raw_dir)

    # Ensure output folder exists before writing Parquet
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Step 2: Open an isolated in-memory DuckDB session
    con = duckdb.connect(database=":memory:")
    try:
        # Collect transparent row-drop metrics before building the unified table
        funnel = _collect_cleaning_funnel(con, paths)

        # Materialize the unified cleaned table inside DuckDB memory
        transform_sql = _build_transform_sql(paths)
        con.execute(f"CREATE TABLE clean_order_items AS {transform_sql}")

        # Step 3: Run strict post-join integrity checks (anti-fan-out & coverage checks)
        audit_row = con.execute(
            """
            SELECT
                COUNT(*) AS final_rows,
                COUNT(DISTINCT (order_id, order_item_id)) AS unique_order_item_keys,
                COUNT(DISTINCT order_id) AS unique_orders,
                SUM(CASE WHEN customer_lat IS NULL OR seller_lat IS NULL THEN 1 ELSE 0 END) AS missing_geo_rows,
                SUM(CASE WHEN avg_review_score IS NULL THEN 1 ELSE 0 END) AS missing_review_rows
            FROM clean_order_items
            """
        ).fetchone()

        final_rows = int(audit_row[0])
        unique_keys = int(audit_row[1])
        duplicate_keys = final_rows - unique_keys
        unique_orders = int(audit_row[2])
        missing_geo_rows = int(audit_row[3])
        missing_review_rows = int(audit_row[4])

        # Hard fail if ANY fan-out occurred during the 9-table join
        if duplicate_keys != 0:
            raise RuntimeError(
                f"FAN-OUT DETECTED: {duplicate_keys} duplicate (order_id, order_item_id) rows found!"
            )

        # Verify clean row count matches our exact funnel math
        expected_rows = (
            funnel["delivered_order_items"]
            - funnel["dropped_missing_timestamps"]
            - funnel["dropped_corrupt_date_sequence"]
        )
        if final_rows != expected_rows:
            raise RuntimeError(
                f"ROW COUNT MISMATCH: expected {expected_rows:,} clean rows, got {final_rows:,}"
            )

        # Step 4: Export verified clean table to Parquet (preserving exact SQL types)
        output_posix = output_path.resolve().as_posix()
        con.execute(f"COPY clean_order_items TO '{output_posix}' (FORMAT PARQUET)")

        # Fetch column count from the written table
        col_count = len(con.execute("DESCRIBE clean_order_items").fetchall())

    finally:
        # Always close the DuckDB connection cleanly
        con.close()

    # Build structured audit summary
    summary = {
        **funnel,
        "final_clean_rows": final_rows,
        "unique_orders": unique_orders,
        "duplicate_order_item_keys": duplicate_keys,
        "column_count": col_count,
        "missing_geo_rows": missing_geo_rows,
        "missing_review_rows": missing_review_rows,
        "output_path": str(output_path),
    }

    # Print clean production audit log to terminal
    print("\n=== STAGE 3: RELATIONAL JOIN & CLEANING AUDIT ===")
    print(f"Raw order_items rows            : {summary['raw_order_items']:>10,}")
    print(f"  - Dropped (non-delivered)     : {summary['dropped_non_delivered']:>10,}")
    print(f"Delivered order_items rows      : {summary['delivered_order_items']:>10,}")
    print(f"  - Dropped (null timestamps)   : {summary['dropped_missing_timestamps']:>10,}")
    print(f"  - Dropped (corrupt dates)     : {summary['dropped_corrupt_date_sequence']:>10,}")
    print("-" * 46)
    print(f"Final clean order_items rows    : {summary['final_clean_rows']:>10,}")
    print(f"Unique delivered orders         : {summary['unique_orders']:>10,}")
    print(f"Duplicate (order_id, item_id)   : {summary['duplicate_order_item_keys']:>10,}")
    print(f"Output columns                  : {summary['column_count']:>10,}")
    print(f"Rows with missing GPS (either)  : {summary['missing_geo_rows']:>10,}")
    print(f"Rows without customer review    : {summary['missing_review_rows']:>10,}")
    print(f"\n[SAVED] Clean Parquet dataset written to: {output_path}")

    return summary


if __name__ == "__main__":
    # Run the relational transform pipeline when invoked as `python -m src.transform`
    run_transform()