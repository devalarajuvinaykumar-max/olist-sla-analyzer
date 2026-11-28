"""Stage 5: Segmented root-cause aggregations and interactive Plotly HTML charts."""

# Standard library imports for OS-safe paths and type hints
from pathlib import Path
from typing import Any

# Third-party libraries for fast SQL aggregation (DuckDB), tables (Pandas), and charts (Plotly)
import duckdb
import pandas as pd
import plotly.graph_objects as go

# Reuse central project paths from previous pipeline stages
from src.ingest import PROJECT_ROOT
from src.metrics import DEFAULT_METRICS_OUTPUT

# Default output folders for summary CSV tables and interactive HTML charts
DEFAULT_TABLES_DIR = PROJECT_ROOT / "data" / "processed" / "tables"
DEFAULT_CHARTS_DIR = PROJECT_ROOT / "data" / "processed" / "charts"

# Minimum volume thresholds to prevent small-sample (1/1 = 100%) distortion in rankings
MIN_CATEGORY_ITEMS = 100
MIN_STATE_ITEMS = 50
MIN_SELLER_ITEMS = 50

# Consistent color palette across all root-cause charts
COLOR_SELLER_DELAY = "#D95F02"   # High-contrast orange for seller dispatch delays
COLOR_CARRIER_DELAY = "#1F77B4"  # Deep blue for carrier / transit delays


def aggregate_by_distance_band(con: duckdb.DuckDBPyConnection, parquet_posix: str) -> pd.DataFrame:
    """Aggregate SLA breach rates and root-cause split across ordered shipping distance bands."""
    sql = f"""
    SELECT
        distance_band,
        -- Assign an explicit numeric sort key so bands order short-to-long instead of alphabetically
        CASE distance_band
            WHEN '0-100 km' THEN 1
            WHEN '100-500 km' THEN 2
            WHEN '500-1000 km' THEN 3
            WHEN '1000-2000 km' THEN 4
            WHEN '2000+ km' THEN 5
            ELSE 6
        END AS sort_order,
        COUNT(*) AS total_items,
        SUM(CASE WHEN is_sla_breach THEN 1 ELSE 0 END) AS breached_items,
        ROUND(100.0 * AVG(CASE WHEN is_sla_breach THEN 1.0 ELSE 0.0 END), 2) AS sla_breach_rate_pct,
        ROUND(
            100.0 * AVG(CASE WHEN delay_root_cause = 'Seller Dispatch Delay' THEN 1.0 ELSE 0.0 END),
            2
        ) AS seller_delay_rate_pct,
        ROUND(
            100.0 * AVG(CASE WHEN delay_root_cause = 'Carrier / Transit Delay' THEN 1.0 ELSE 0.0 END),
            2
        ) AS carrier_delay_rate_pct,
        ROUND(MEDIAN(actual_delivery_days), 2) AS median_actual_days,
        ROUND(MEDIAN(carrier_transit_days), 2) AS median_transit_days,
        ROUND(AVG(avg_review_score), 2) AS avg_review_score
    FROM read_parquet('{parquet_posix}')
    GROUP BY distance_band
    ORDER BY sort_order ASC
    """
    return con.execute(sql).df()


def aggregate_by_category(
    con: duckdb.DuckDBPyConnection,
    parquet_posix: str,
    min_items: int = MIN_CATEGORY_ITEMS,
) -> pd.DataFrame:
    """Aggregate SLA breach rates by English product category above a minimum item volume."""
    sql = f"""
    SELECT
        product_category_name_english AS category,
        COUNT(*) AS total_items,
        SUM(CASE WHEN is_sla_breach THEN 1 ELSE 0 END) AS breached_items,
        ROUND(100.0 * AVG(CASE WHEN is_sla_breach THEN 1.0 ELSE 0.0 END), 2) AS sla_breach_rate_pct,
        ROUND(
            100.0 * AVG(CASE WHEN delay_root_cause = 'Seller Dispatch Delay' THEN 1.0 ELSE 0.0 END),
            2
        ) AS seller_delay_rate_pct,
        ROUND(
            100.0 * AVG(CASE WHEN delay_root_cause = 'Carrier / Transit Delay' THEN 1.0 ELSE 0.0 END),
            2
        ) AS carrier_delay_rate_pct,
        ROUND(MEDIAN(seller_dispatch_days), 2) AS median_dispatch_days,
        ROUND(MEDIAN(carrier_transit_days), 2) AS median_transit_days,
        ROUND(AVG(avg_review_score), 2) AS avg_review_score
    FROM read_parquet('{parquet_posix}')
    GROUP BY product_category_name_english
    HAVING COUNT(*) >= {min_items}
    ORDER BY sla_breach_rate_pct DESC, breached_items DESC
    """
    return con.execute(sql).df()


def aggregate_by_seller_state(
    con: duckdb.DuckDBPyConnection,
    parquet_posix: str,
    min_items: int = MIN_STATE_ITEMS,
) -> pd.DataFrame:
    """Aggregate SLA breach rates, distance, and root cause across active Brazilian seller states."""
    sql = f"""
    SELECT
        seller_state,
        COUNT(*) AS total_items,
        SUM(CASE WHEN is_sla_breach THEN 1 ELSE 0 END) AS breached_items,
        ROUND(100.0 * AVG(CASE WHEN is_sla_breach THEN 1.0 ELSE 0.0 END), 2) AS sla_breach_rate_pct,
        ROUND(
            100.0 * AVG(CASE WHEN delay_root_cause = 'Seller Dispatch Delay' THEN 1.0 ELSE 0.0 END),
            2
        ) AS seller_delay_rate_pct,
        ROUND(
            100.0 * AVG(CASE WHEN delay_root_cause = 'Carrier / Transit Delay' THEN 1.0 ELSE 0.0 END),
            2
        ) AS carrier_delay_rate_pct,
        -- Share of a state's breaches attributable to seller dispatch lag (NULLIF avoids /0)
        COALESCE(
            ROUND(
                100.0
                * SUM(CASE WHEN delay_root_cause = 'Seller Dispatch Delay' THEN 1 ELSE 0 END)
                / NULLIF(SUM(CASE WHEN is_sla_breach THEN 1 ELSE 0 END), 0),
                1
            ),
            0.0
        ) AS seller_share_of_breaches_pct,
        ROUND(MEDIAN(shipping_distance_km), 1) AS median_distance_km,
        ROUND(MEDIAN(seller_dispatch_days), 2) AS median_dispatch_days,
        ROUND(MEDIAN(carrier_transit_days), 2) AS median_transit_days
    FROM read_parquet('{parquet_posix}')
    GROUP BY seller_state
    HAVING COUNT(*) >= {min_items}
    ORDER BY sla_breach_rate_pct DESC, total_items DESC
    """
    return con.execute(sql).df()


def aggregate_top_offending_sellers(
    con: duckdb.DuckDBPyConnection,
    parquet_posix: str,
    min_items: int = MIN_SELLER_ITEMS,
    top_n: int = 15,
) -> pd.DataFrame:
    """Identify the top offending sellers above minimum order-item volume with root-cause split."""
    sql = f"""
    SELECT
        seller_id,
        -- Short readable label for horizontal bar charts (first 8 hash chars + state)
        SUBSTRING(seller_id, 1, 8) || ' (' || seller_state || ')' AS seller_label,
        seller_state,
        seller_city,
        COUNT(*) AS total_items,
        SUM(CASE WHEN is_sla_breach THEN 1 ELSE 0 END) AS breached_items,
        ROUND(100.0 * AVG(CASE WHEN is_sla_breach THEN 1.0 ELSE 0.0 END), 2) AS sla_breach_rate_pct,
        ROUND(
            100.0 * AVG(CASE WHEN delay_root_cause = 'Seller Dispatch Delay' THEN 1.0 ELSE 0.0 END),
            2
        ) AS seller_delay_rate_pct,
        ROUND(
            100.0 * AVG(CASE WHEN delay_root_cause = 'Carrier / Transit Delay' THEN 1.0 ELSE 0.0 END),
            2
        ) AS carrier_delay_rate_pct,
        ROUND(MEDIAN(seller_dispatch_days), 2) AS median_dispatch_days,
        ROUND(MEDIAN(carrier_transit_days), 2) AS median_transit_days,
        ROUND(AVG(avg_review_score), 2) AS avg_review_score
    FROM read_parquet('{parquet_posix}')
    GROUP BY seller_id, seller_state, seller_city
    HAVING COUNT(*) >= {min_items}
    ORDER BY sla_breach_rate_pct DESC, breached_items DESC
    LIMIT {top_n}
    """
    return con.execute(sql).df()


def plot_distance_band_chart(df: pd.DataFrame, output_path: Path) -> None:
    """Export stacked bar chart of SLA breach rate split by root cause across distance bands."""
    fig = go.Figure()

    # Base stack: Carrier / Transit Delay rate (%)
    fig.add_trace(
        go.Bar(
            name="Carrier / Transit Delay",
            x=df["distance_band"].tolist(),
            y=df["carrier_delay_rate_pct"].tolist(),
            marker_color=COLOR_CARRIER_DELAY,
            customdata=df[["total_items", "breached_items", "median_transit_days"]].to_numpy(),
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Carrier Delay Rate: %{y:.2f}%<br>"
                "Total Items: %{customdata[0]:,}<br>"
                "Total Breaches: %{customdata[1]:,}<br>"
                "Median Transit: %{customdata[2]:.2f} days<extra></extra>"
            ),
        )
    )

    # Top stack: Seller Dispatch Delay rate (%)
    fig.add_trace(
        go.Bar(
            name="Seller Dispatch Delay",
            x=df["distance_band"].tolist(),
            y=df["seller_delay_rate_pct"].tolist(),
            marker_color=COLOR_SELLER_DELAY,
            text=[f"{v:.1f}%" for v in df["sla_breach_rate_pct"].tolist()],
            textposition="outside",
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Seller Dispatch Delay Rate: %{y:.2f}%<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        title="SLA Breach Rate by Shipping Distance Band (Root-Cause Split)",
        xaxis_title="Shipping Distance Band (Seller to Customer)",
        yaxis_title="SLA Breach Rate (%)",
        barmode="stack",
        template="plotly_white",
        legend_title="Delay Root Cause",
        height=520,
    )
    # Use CDN Plotly JS so each HTML report stays lightweight and opens cleanly in any browser
    fig.write_html(str(output_path), include_plotlyjs="cdn")


def plot_category_chart(df: pd.DataFrame, output_path: Path, top_n: int = 15) -> None:
    """Export horizontal stacked bar chart of the Top N worst-performing English categories."""
    # Take Top N worst categories and reverse so the highest breach rate sits at the top
    top_df = df.head(top_n).iloc[::-1]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Carrier / Transit Delay",
            y=top_df["category"].tolist(),
            x=top_df["carrier_delay_rate_pct"].tolist(),
            orientation="h",
            marker_color=COLOR_CARRIER_DELAY,
            customdata=top_df[
                ["total_items", "breached_items", "median_dispatch_days", "avg_review_score"]
            ].to_numpy(),
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Carrier Delay Rate: %{x:.2f}%<br>"
                "Items: %{customdata[0]:,} | Breaches: %{customdata[1]:,}<br>"
                "Median Dispatch: %{customdata[2]:.2f}d | Avg Review: %{customdata[3]:.2f}<extra></extra>"
            ),
        )
    )
    fig.add_trace(
        go.Bar(
            name="Seller Dispatch Delay",
            y=top_df["category"].tolist(),
            x=top_df["seller_delay_rate_pct"].tolist(),
            orientation="h",
            marker_color=COLOR_SELLER_DELAY,
            text=[f"{v:.1f}%" for v in top_df["sla_breach_rate_pct"].tolist()],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Seller Dispatch Delay Rate: %{x:.2f}%<extra></extra>",
        )
    )

    fig.update_layout(
        title=f"Top {top_n} Product Categories by SLA Breach Rate (Min {MIN_CATEGORY_ITEMS} Items)",
        xaxis_title="SLA Breach Rate (%)",
        yaxis_title="Product Category (English)",
        barmode="stack",
        template="plotly_white",
        legend_title="Delay Root Cause",
        height=600,
        margin=dict(l=180),
    )
    fig.write_html(str(output_path), include_plotlyjs="cdn")


def plot_seller_state_chart(df: pd.DataFrame, output_path: Path) -> None:
    """Export interactive bubble chart comparing seller state breach rate, distance, and volume."""
    # Scale bubble diameters smoothly using square root of volume so SP does not hide small states
    max_items = float(df["total_items"].max())
    sizes = [12.0 + 48.0 * ((float(v) / max_items) ** 0.5) for v in df["total_items"].tolist()]

    fig = go.Figure(
        data=[
            go.Scatter(
                x=df["median_distance_km"].tolist(),
                y=df["sla_breach_rate_pct"].tolist(),
                mode="markers+text",
                text=df["seller_state"].tolist(),
                textposition="top center",
                marker=dict(
                    size=sizes,
                    color=df["seller_share_of_breaches_pct"].tolist(),
                    colorscale="YlOrRd",
                    showscale=True,
                    colorbar=dict(title="Seller Share<br>of Breaches (%)"),
                    line=dict(width=1, color="#333333"),
                ),
                customdata=df[
                    [
                        "seller_state",
                        "total_items",
                        "breached_items",
                        "seller_share_of_breaches_pct",
                        "median_dispatch_days",
                    ]
                ].to_numpy(),
                hovertemplate=(
                    "<b>Seller State: %{customdata[0]}</b><br>"
                    "SLA Breach Rate: %{y:.2f}%<br>"
                    "Median Distance: %{x:.1f} km<br>"
                    "Items: %{customdata[1]:,} | Breaches: %{customdata[2]:,}<br>"
                    "Seller Share of Breaches: %{customdata[3]:.1f}%<br>"
                    "Median Dispatch Lag: %{customdata[4]:.2f} days<extra></extra>"
                ),
            )
        ]
    )

    fig.update_layout(
        title=f"Seller State SLA Breach Rate vs. Median Shipping Distance (Min {MIN_STATE_ITEMS} Items)",
        xaxis_title="Median Shipping Distance (km)",
        yaxis_title="SLA Breach Rate (%)",
        template="plotly_white",
        height=560,
    )
    fig.write_html(str(output_path), include_plotlyjs="cdn")


def plot_top_sellers_chart(df: pd.DataFrame, output_path: Path) -> None:
    """Export horizontal stacked bar chart of Top 15 offending sellers split by delay root cause."""
    # Reverse order so the worst offending seller appears at the top of the chart
    ordered = df.iloc[::-1]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Carrier / Transit Delay",
            y=ordered["seller_label"].tolist(),
            x=ordered["carrier_delay_rate_pct"].tolist(),
            orientation="h",
            marker_color=COLOR_CARRIER_DELAY,
            customdata=ordered[
                [
                    "seller_city",
                    "total_items",
                    "breached_items",
                    "median_dispatch_days",
                    "avg_review_score",
                ]
            ].to_numpy(),
            hovertemplate=(
                "<b>%{y}</b> (%{customdata[0]})<br>"
                "Carrier Delay Rate: %{x:.2f}%<br>"
                "Items: %{customdata[1]:,} | Breaches: %{customdata[2]:,}<br>"
                "Median Dispatch: %{customdata[3]:.2f}d | Avg Review: %{customdata[4]:.2f}<extra></extra>"
            ),
        )
    )
    fig.add_trace(
        go.Bar(
            name="Seller Dispatch Delay",
            y=ordered["seller_label"].tolist(),
            x=ordered["seller_delay_rate_pct"].tolist(),
            orientation="h",
            marker_color=COLOR_SELLER_DELAY,
            text=[
                f"{rate:.1f}% ({int(cnt)} late)"
                for rate, cnt in zip(
                    ordered["sla_breach_rate_pct"].tolist(),
                    ordered["breached_items"].tolist(),
                )
            ],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Seller Dispatch Delay Rate: %{x:.2f}%<extra></extra>",
        )
    )

    fig.update_layout(
        title=f"Top {len(df)} Offending Sellers by SLA Breach Rate (Min {MIN_SELLER_ITEMS} Items)",
        xaxis_title="SLA Breach Rate (%)",
        yaxis_title="Seller ID Prefix (State)",
        barmode="stack",
        template="plotly_white",
        legend_title="Delay Root Cause",
        height=600,
        margin=dict(l=160),
    )
    fig.write_html(str(output_path), include_plotlyjs="cdn")


def run_analysis(
    input_path: Path = DEFAULT_METRICS_OUTPUT,
    tables_dir: Path = DEFAULT_TABLES_DIR,
    charts_dir: Path = DEFAULT_CHARTS_DIR,
) -> dict[str, Any]:
    """Run all 4 root-cause aggregations, save CSV summaries, and export Plotly HTML charts."""
    # Fail fast if Stage 4 metrics Parquet has not been built yet
    if not input_path.exists():
        raise FileNotFoundError(
            f"Stage 4 metrics dataset not found at {input_path}. Run `python -m src.metrics` first."
        )

    tables_dir.mkdir(parents=True, exist_ok=True)
    charts_dir.mkdir(parents=True, exist_ok=True)
    parquet_posix = input_path.resolve().as_posix()

    # Step 1: Execute all 4 analytical SQL queries directly over the Stage 4 Parquet file
    con = duckdb.connect(database=":memory:")
    try:
        dist_df = aggregate_by_distance_band(con, parquet_posix)
        cat_df = aggregate_by_category(con, parquet_posix)
        state_df = aggregate_by_seller_state(con, parquet_posix)
        sellers_df = aggregate_top_offending_sellers(con, parquet_posix)
    finally:
        con.close()

    # Step 2: Export clean summary CSVs for tabular review and README documentation
    dist_df.drop(columns=["sort_order"]).to_csv(tables_dir / "sla_by_distance_band.csv", index=False)
    cat_df.to_csv(tables_dir / "sla_by_category.csv", index=False)
    state_df.to_csv(tables_dir / "sla_by_seller_state.csv", index=False)
    sellers_df.to_csv(tables_dir / "top_offending_sellers.csv", index=False)

    # Step 3: Export 4 interactive Plotly HTML charts
    chart_paths = [
        charts_dir / "01_sla_breach_by_distance_band.html",
        charts_dir / "02_sla_breach_by_category.html",
        charts_dir / "03_sla_breach_by_seller_state.html",
        charts_dir / "04_top_offending_sellers.html",
    ]
    plot_distance_band_chart(dist_df, chart_paths[0])
    plot_category_chart(cat_df, chart_paths[1])
    plot_seller_state_chart(state_df, chart_paths[2])
    plot_top_sellers_chart(sellers_df, chart_paths[3])

    # Step 4: Print concise root-cause executive readout to terminal
    print("\n=== STAGE 5: ROOT-CAUSE SEGMENTATION SUMMARY ===")
    print("\n1) SLA Breach Rate by Distance Band:")
    print(
        dist_df[
            [
                "distance_band",
                "total_items",
                "sla_breach_rate_pct",
                "seller_delay_rate_pct",
                "carrier_delay_rate_pct",
                "median_transit_days",
            ]
        ].to_string(index=False)
    )

    print(f"\n2) Top 5 Worst Categories (out of {len(cat_df)} categories with >= {MIN_CATEGORY_ITEMS} items):")
    print(
        cat_df.head(5)[
            [
                "category",
                "total_items",
                "sla_breach_rate_pct",
                "seller_delay_rate_pct",
                "carrier_delay_rate_pct",
                "avg_review_score",
            ]
        ].to_string(index=False)
    )

    print(f"\n3) Top 5 Seller States by Breach Rate (out of {len(state_df)} states with >= {MIN_STATE_ITEMS} items):")
    print(
        state_df.head(5)[
            [
                "seller_state",
                "total_items",
                "sla_breach_rate_pct",
                "seller_share_of_breaches_pct",
                "median_distance_km",
            ]
        ].to_string(index=False)
    )

    print(f"\n4) Top 5 Offending Sellers (min {MIN_SELLER_ITEMS} items):")
    print(
        sellers_df.head(5)[
            [
                "seller_label",
                "total_items",
                "breached_items",
                "sla_breach_rate_pct",
                "seller_delay_rate_pct",
                "carrier_delay_rate_pct",
            ]
        ].to_string(index=False)
    )

    print(f"\n[SAVED] 4 CSV summary tables written to: {tables_dir}")
    print(f"[SAVED] 4 Interactive HTML charts written to: {charts_dir}")

    return {
        "distance_bands_total_items": int(dist_df["total_items"].sum()),
        "qualified_categories": int(len(cat_df)),
        "qualified_seller_states": int(len(state_df)),
        "top_offending_sellers_count": int(len(sellers_df)),
        "chart_paths": [str(p) for p in chart_paths],
    }


if __name__ == "__main__":
    # Run Stage 5 root-cause analysis when invoked as `python -m src.analyze`
    run_analysis()