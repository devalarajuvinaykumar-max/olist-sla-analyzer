"""Stage 4: Engineer delivery SLA, dispatch lag, root-cause, and Haversine distance metrics."""

# Standard library imports for OS-safe file paths and type annotations
from pathlib import Path
from typing import Any

# Third-party libraries for Parquet I/O (DuckDB) and vectorized numerical engineering (NumPy/Pandas)
import duckdb
import numpy as np
import pandas as pd

# Reuse project paths from previous stages
from src.ingest import PROJECT_ROOT
from src.transform import DEFAULT_CLEAN_OUTPUT

# Output path for the metric-enriched Parquet dataset consumed by Stages 5 and 6
DEFAULT_METRICS_OUTPUT = PROJECT_ROOT / "data" / "processed" / "olist_sla_metrics.parquet"

# Mean Earth radius in kilometers for the Haversine great-circle distance formula
EARTH_RADIUS_KM = 6371.0

# Exact number of seconds in one 24-hour day for fractional-day duration calculations
SECONDS_PER_DAY = 86400.0


def compute_haversine_km(
    lat1: pd.Series,
    lng1: pd.Series,
    lat2: pd.Series,
    lng2: pd.Series,
) -> np.ndarray:
    """Compute vectorized great-circle distance (km) between two lat/lng series, preserving NaNs."""
    # Convert degrees to radians across entire NumPy arrays in one vectorized pass
    phi1 = np.radians(lat1.to_numpy(dtype=np.float64))
    phi2 = np.radians(lat2.to_numpy(dtype=np.float64))
    delta_phi = np.radians((lat2 - lat1).to_numpy(dtype=np.float64))
    delta_lambda = np.radians((lng2 - lng1).to_numpy(dtype=np.float64))

    # Apply the Haversine formula: a = sin^2(dphi/2) + cos(phi1)*cos(phi2)*sin^2(dlambda/2)
    a = (
        np.sin(delta_phi / 2.0) ** 2
        + np.cos(phi1) * np.cos(phi2) * (np.sin(delta_lambda / 2.0) ** 2)
    )

    # Guard against tiny floating-point overshoot (e.g., 1.0000000000000002) before sqrt/arcsin
    a_clamped = np.clip(a, 0.0, 1.0)

    # Central angle c = 2 * arcsin(sqrt(a)), scaled by Earth's radius in kilometers
    distance_km = 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a_clamped))

    # Round to 2 decimal places while leaving NaN values untouched for missing GPS records
    return np.round(distance_km, 2)


def assign_distance_band(distance_km: pd.Series) -> np.ndarray:
    """Bucket continuous shipping distances into business-readable mileage bands."""
    # Define mutually exclusive upper-bound rules evaluated in order
    conditions = [
        distance_km.isna(),
        distance_km < 100.0,
        distance_km < 500.0,
        distance_km < 1000.0,
        distance_km < 2000.0,
    ]
    labels = [
        "Unknown",
        "0-100 km",
        "100-500 km",
        "500-1000 km",
        "1000-2000 km",
    ]
    # Any valid distance >= 2000 km falls into the default "2000+ km" bucket
    return np.select(conditions, labels, default="2000+ km")


def engineer_sla_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add all SLA timing, breach, root-cause, and shipping-distance columns to clean order-items."""
    # Work on a copy so callers' input DataFrames are never mutated unexpectedly
    out = df.copy()

    # 1. Core end-to-end delivery durations (fractional days preserve sub-day precision)
    out["actual_delivery_days"] = (
        (out["order_delivered_customer_date"] - out["order_purchase_timestamp"]).dt.total_seconds()
        / SECONDS_PER_DAY
    ).round(3)

    out["promised_delivery_days"] = (
        (out["order_estimated_delivery_date"] - out["order_purchase_timestamp"]).dt.total_seconds()
        / SECONDS_PER_DAY
    ).round(3)

    # Signed delay: positive = late (SLA breached), zero or negative = on time / early
    out["delay_days"] = (
        (out["order_delivered_customer_date"] - out["order_estimated_delivery_date"]).dt.total_seconds()
        / SECONDS_PER_DAY
    ).round(3)

    # 2. Decompose total delivery into seller handoff lag + carrier transit time
    out["seller_dispatch_days"] = (
        (out["order_delivered_carrier_date"] - out["order_purchase_timestamp"]).dt.total_seconds()
        / SECONDS_PER_DAY
    ).round(3)

    out["carrier_transit_days"] = (
        (out["order_delivered_customer_date"] - out["order_delivered_carrier_date"]).dt.total_seconds()
        / SECONDS_PER_DAY
    ).round(3)

    # 3. SLA breach indicators and non-negative lateness magnitude
    out["is_sla_breach"] = out["delay_days"] > 0.0
    out["late_delay_days"] = np.maximum(out["delay_days"], 0.0).round(3)

    # Flag whether the seller missed Olist's internal carrier handoff deadline
    out["seller_limit_breach"] = (
        out["order_delivered_carrier_date"] > out["shipping_limit_date"]
    )

    # Attribute late orders cleanly between seller handoff misses and carrier transit delays
    out["delay_root_cause"] = np.select(
        [
            ~out["is_sla_breach"],
            out["is_sla_breach"] & out["seller_limit_breach"],
        ],
        [
            "On Time",
            "Seller Dispatch Delay",
        ],
        default="Carrier / Transit Delay",
    )

    # 4. Vectorized Haversine distance between seller and customer zip centroids (km)
    out["shipping_distance_km"] = compute_haversine_km(
        lat1=out["seller_lat"],
        lng1=out["seller_lng"],
        lat2=out["customer_lat"],
        lng2=out["customer_lng"],
    )

    # 5. Business-readable shipping distance band for Stage 5 segmentation
    out["distance_band"] = assign_distance_band(out["shipping_distance_km"])

    return out


def run_metrics(
    input_path: Path = DEFAULT_CLEAN_OUTPUT,
    output_path: Path = DEFAULT_METRICS_OUTPUT,
) -> dict[str, Any]:
    """Load Stage 3 Parquet, engineer SLA metrics, verify invariants, and save Stage 4 Parquet."""
    # Fail fast if Stage 3 output has not been generated yet
    if not input_path.exists():
        raise FileNotFoundError(
            f"Stage 3 clean dataset not found at {input_path}. Run `python -m src.transform` first."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    input_posix = input_path.resolve().as_posix()
    output_posix = output_path.resolve().as_posix()

    # Step 1: Read Stage 3 Parquet via DuckDB natively (no pyarrow dependency required)
    con = duckdb.connect(database=":memory:")
    try:
        clean_df = con.execute(f"SELECT * FROM read_parquet('{input_posix}')").df()

        # Step 2: Engineer all 10 SLA and logistics metrics
        metrics_df = engineer_sla_features(clean_df)

        # Step 3: Enforce strict metric sanity invariants before writing output
        if len(metrics_df) != len(clean_df):
            raise RuntimeError(
                f"ROW COUNT DRIFT: input had {len(clean_df):,} rows, output has {len(metrics_df):,}"
            )

        neg_actual = int((metrics_df["actual_delivery_days"] < 0).sum())
        neg_dispatch = int((metrics_df["seller_dispatch_days"] < 0).sum())
        neg_transit = int((metrics_df["carrier_transit_days"] < 0).sum())
        if neg_actual or neg_dispatch or neg_transit:
            raise RuntimeError(
                f"NEGATIVE DURATIONS DETECTED: actual={neg_actual}, "
                f"dispatch={neg_dispatch}, transit={neg_transit}"
            )

        # Step 4: Register enriched DataFrame in DuckDB and export typed Parquet
        con.register("metrics_view", metrics_df)
        con.execute(f"COPY metrics_view TO '{output_posix}' (FORMAT PARQUET)")
    finally:
        con.close()

    # Compute executive KPI summary for terminal verification
    total_rows = int(len(metrics_df))
    breach_mask = metrics_df["is_sla_breach"]
    breach_count = int(breach_mask.sum())
    breach_rate_pct = round(breach_count / total_rows * 100.0, 2)
    root_cause_counts = metrics_df["delay_root_cause"].value_counts().to_dict()

    summary: dict[str, Any] = {
        "total_rows": total_rows,
        "column_count": int(len(metrics_df.columns)),
        "sla_breach_count": breach_count,
        "sla_breach_rate_pct": breach_rate_pct,
        "median_actual_delivery_days": round(float(metrics_df["actual_delivery_days"].median()), 2),
        "mean_actual_delivery_days": round(float(metrics_df["actual_delivery_days"].mean()), 2),
        "median_seller_dispatch_days": round(float(metrics_df["seller_dispatch_days"].median()), 2),
        "median_carrier_transit_days": round(float(metrics_df["carrier_transit_days"].median()), 2),
        "median_late_delay_days_when_breached": round(
            float(metrics_df.loc[breach_mask, "delay_days"].median()), 2
        ),
        "mean_late_delay_days_when_breached": round(
            float(metrics_df.loc[breach_mask, "delay_days"].mean()), 2
        ),
        "median_shipping_distance_km": round(float(metrics_df["shipping_distance_km"].median()), 1),
        "missing_distance_rows": int(metrics_df["shipping_distance_km"].isna().sum()),
        "root_cause_counts": {k: int(v) for k, v in root_cause_counts.items()},
        "output_path": str(output_path),
    }

    # Print structured SLA metric audit to terminal
    print("\n=== STAGE 4: SLA METRIC ENGINEERING SUMMARY ===")
    print(f"Total order-item rows               : {summary['total_rows']:>10,}")
    print(f"Total output columns                : {summary['column_count']:>10,}")
    print(f"SLA breached items                  : {summary['sla_breach_count']:>10,} ({summary['sla_breach_rate_pct']}%)")
    print(f"Median / Mean actual delivery (days): {summary['median_actual_delivery_days']:>6.2f} / {summary['mean_actual_delivery_days']:.2f}")
    print(f"Median seller dispatch lag (days)   : {summary['median_seller_dispatch_days']:>10.2f}")
    print(f"Median carrier transit time (days)  : {summary['median_carrier_transit_days']:>10.2f}")
    print(f"Late delay when breached (med/mean) : {summary['median_late_delay_days_when_breached']:>6.2f} / {summary['mean_late_delay_days_when_breached']:.2f} days")
    print(f"Median shipping distance (km)       : {summary['median_shipping_distance_km']:>10.1f}")
    print(f"Rows with unknown distance (NaN)    : {summary['missing_distance_rows']:>10,}")
    print("\n--- SLA Root-Cause Breakdown ---")
    for cause, cnt in summary["root_cause_counts"].items():
        pct = cnt / total_rows * 100.0
        print(f"  {cause:<26}: {cnt:>10,} ({pct:>5.2f}%)")
    print(f"\n[SAVED] SLA metrics Parquet written to: {output_path}")

    return summary


if __name__ == "__main__":
    # Run Stage 4 metric engineering when invoked as `python -m src.metrics`
    run_metrics()