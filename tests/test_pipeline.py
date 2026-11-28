"""Stage 6: Automated pytest data-quality and metric tests for the Olist SLA pipeline."""

# Standard library imports for temporary test paths
from pathlib import Path

# Third-party testing and data libraries
import duckdb
import numpy as np
import pandas as pd
import pytest

# Import pipeline entry points and metric functions under test
from src.metrics import (
    DEFAULT_METRICS_OUTPUT,
    assign_distance_band,
    compute_haversine_km,
    engineer_sla_features,
    run_metrics,
)

# Required Stage 4 engineered columns that must appear in the final metrics dataset
EXPECTED_ENGINEERED_COLUMNS = {
    "actual_delivery_days",
    "promised_delivery_days",
    "delay_days",
    "seller_dispatch_days",
    "carrier_transit_days",
    "is_sla_breach",
    "late_delay_days",
    "seller_limit_breach",
    "delay_root_cause",
    "shipping_distance_km",
    "distance_band",
}

# Core Stage 3 columns expected to survive into Stage 4
EXPECTED_CORE_COLUMNS = {
    "order_id",
    "order_item_id",
    "seller_id",
    "product_category_name_english",
    "order_purchase_timestamp",
    "shipping_limit_date",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
}


@pytest.fixture(scope="session")
def metrics_df() -> pd.DataFrame:
    """Load the generated Stage 4 SLA metrics Parquet file once per pytest session."""
    # Skip gracefully if Stage 4 has not generated the Parquet artifact yet
    if not DEFAULT_METRICS_OUTPUT.exists():
        pytest.skip(f"Missing Stage 4 output at {DEFAULT_METRICS_OUTPUT}; run `python -m src.metrics` first.")

    parquet_posix = DEFAULT_METRICS_OUTPUT.resolve().as_posix()
    con = duckdb.connect(database=":memory:")
    try:
        # Read via DuckDB so tests do not require an extra pyarrow dependency
        return con.execute(f"SELECT * FROM read_parquet('{parquet_posix}')").df()
    finally:
        con.close()


def test_zero_duplicate_order_item_keys(metrics_df: pd.DataFrame) -> None:
    """Verify composite key (order_id, order_item_id) has zero nulls and zero duplicates."""
    # Neither component of the composite primary key may be null
    assert metrics_df["order_id"].notna().all(), "Found null order_id values"
    assert metrics_df["order_item_id"].notna().all(), "Found null order_item_id values"

    # Row count must match unique (order_id, order_item_id) pairs (no join fan-out)
    unique_pairs = len(metrics_df[["order_id", "order_item_id"]].drop_duplicates())
    assert len(metrics_df) == unique_pairs, (
        f"Expected {unique_pairs} unique (order_id, order_item_id) rows, found {len(metrics_df)}"
    )


def test_valid_date_sequences_and_non_negative_durations(metrics_df: pd.DataFrame) -> None:
    """Verify chronological timestamp ordering and non-negative delivery/dispatch/transit durations."""
    # Carrier handoff must not precede order purchase; customer delivery must not precede handoff
    assert (
        metrics_df["order_delivered_carrier_date"] >= metrics_df["order_purchase_timestamp"]
    ).all(), "Found rows where carrier delivery precedes order purchase"

    assert (
        metrics_df["order_delivered_customer_date"] >= metrics_df["order_delivered_carrier_date"]
    ).all(), "Found rows where customer delivery precedes carrier delivery"

    # All computed duration columns must be >= 0.0 and contain no NaNs
    for col in ("actual_delivery_days", "seller_dispatch_days", "carrier_transit_days"):
        assert metrics_df[col].notna().all(), f"Found null values in {col}"
        assert (metrics_df[col] >= 0.0).all(), f"Found negative values in {col}"


def test_expected_schema_and_sla_flag_consistency(metrics_df: pd.DataFrame) -> None:
    """Verify required columns exist and SLA breach/root-cause flags follow exact rules."""
    actual_cols = set(metrics_df.columns)
    missing_core = EXPECTED_CORE_COLUMNS - actual_cols
    missing_engineered = EXPECTED_ENGINEERED_COLUMNS - actual_cols

    assert not missing_core, f"Missing core columns: {sorted(missing_core)}"
    assert not missing_engineered, f"Missing engineered SLA columns: {sorted(missing_engineered)}"

    # SLA breach flag must strictly equal delay_days > 0.0
    expected_breach = metrics_df["delay_days"] > 0.0
    assert (metrics_df["is_sla_breach"] == expected_breach).all(), (
        "is_sla_breach disagrees with (delay_days > 0.0)"
    )

    # Root-cause categories must stay within the exact allowed set
    valid_causes = {"On Time", "Seller Dispatch Delay", "Carrier / Transit Delay"}
    observed_causes = set(metrics_df["delay_root_cause"].dropna().unique())
    assert observed_causes.issubset(valid_causes), f"Unexpected delay_root_cause labels: {observed_causes}"


def test_haversine_distance_and_missing_gps_handling() -> None:
    """Verify Haversine distance math, zero-distance identity, and NaN preservation."""
    # Row 0: Sao Paulo to Rio de Janeiro (~357 km)
    # Row 1: Identical point (0.0 km)
    # Row 2: Missing customer latitude -> NaN distance and 'Unknown' band
    s_lat = pd.Series([-23.5505, -23.5505, -23.5505], dtype="float64")
    s_lng = pd.Series([-46.6333, -46.6333, -46.6333], dtype="float64")
    c_lat = pd.Series([-22.9068, -23.5505, np.nan], dtype="float64")
    c_lng = pd.Series([-43.1729, -46.6333, -46.6333], dtype="float64")

    distances = compute_haversine_km(s_lat, s_lng, c_lat, c_lng)
    bands = assign_distance_band(pd.Series(distances))

    assert 350.0 <= distances[0] <= 365.0, f"Unexpected SP-to-RJ distance: {distances[0]}"
    assert distances[1] == 0.0, f"Expected 0.0 km for identical points, got {distances[1]}"
    assert np.isnan(distances[2]), "Expected NaN distance when coordinate is missing"
    assert bands[2] == "Unknown", f"Expected 'Unknown' band for NaN distance, got {bands[2]}"


def test_run_metrics_end_to_end_on_synthetic_sample(tmp_path: Path) -> None:
    """Verify run_metrics() works end-to-end on a temporary synthetic Stage 3 Parquet file."""
    # Construct a minimal 2-row synthetic Stage 3 DataFrame (1 on-time, 1 late seller dispatch)
    sample_df = pd.DataFrame(
        {
            "order_id": ["ord_test_1", "ord_test_2"],
            "order_item_id": [1, 1],
            "seller_id": ["sel_1", "sel_2"],
            "product_category_name_english": ["electronics", "furniture_decor"],
            "order_purchase_timestamp": pd.to_datetime(
                ["2026-01-01 10:00:00", "2026-01-02 10:00:00"]
            ),
            "order_approved_at": pd.to_datetime(
                ["2026-01-01 10:30:00", "2026-01-02 11:00:00"]
            ),
            "shipping_limit_date": pd.to_datetime(
                ["2026-01-04 10:00:00", "2026-01-04 10:00:00"]
            ),
            "order_delivered_carrier_date": pd.to_datetime(
                ["2026-01-02 10:00:00", "2026-01-06 10:00:00"]
            ),
            "order_delivered_customer_date": pd.to_datetime(
                ["2026-01-05 10:00:00", "2026-01-12 10:00:00"]
            ),
            "order_estimated_delivery_date": pd.to_datetime(
                ["2026-01-10 10:00:00", "2026-01-08 10:00:00"]
            ),
            "seller_lat": [-23.5505, -23.5505],
            "seller_lng": [-46.6333, -46.6333],
            "customer_lat": [-23.5505, -22.9068],
            "customer_lng": [-46.6333, -43.1729],
        }
    )

    # Verify helper directly before writing temporary Parquet input
    engineered = engineer_sla_features(sample_df)
    assert list(engineered["is_sla_breach"]) == [False, True]
    assert list(engineered["delay_root_cause"]) == ["On Time", "Seller Dispatch Delay"]

    # Write synthetic Stage 3 Parquet to pytest's isolated tmp_path directory
    input_parquet = tmp_path / "synthetic_clean.parquet"
    output_parquet = tmp_path / "synthetic_metrics.parquet"
    con = duckdb.connect(database=":memory:")
    try:
        con.register("sample_view", sample_df)
        con.execute(f"COPY sample_view TO '{input_parquet.resolve().as_posix()}' (FORMAT PARQUET)")
    finally:
        con.close()

    # Execute run_metrics against the temporary paths
    summary = run_metrics(input_path=input_parquet, output_path=output_parquet)

    assert summary["total_rows"] == 2
    assert summary["sla_breach_count"] == 1
    assert output_parquet.exists(), "Expected synthetic metrics Parquet output to be created"