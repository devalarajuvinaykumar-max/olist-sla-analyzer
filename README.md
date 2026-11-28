# olist-sla-analyzer
# Multi-Table E-Commerce Delivery SLA Analyzer

End-to-end data engineering and root-cause analytics pipeline built on the 9-table Olist Brazilian E-Commerce dataset using Python, `pandas`, `duckdb`, `plotly`, and `pytest`.

## What It Does
- **Ingests & Profiles (`src/ingest.py`):** Validates the 9 Olist raw CSVs, checks primary/composite keys, profiles types and missing values, and exports `data/processed/ingestion_profile.json`.
- **Relational Join & Cleaning (`src/transform.py`):** Uses DuckDB CTEs to deduplicate/aggregate multi-row tables (`order_payments`, `order_reviews`, `geolocation`), filter to valid delivered timestamps (`109,952` clean order-item rows across `96,281` orders, `0` composite-key duplicates), and save `data/processed/olist_order_items_clean.parquet`.
- **SLA & Distance Metrics (`src/metrics.py`):** Computes delivery, seller dispatch, and carrier transit durations, SLA breach flags (`7.92%` breach rate across `109,952` items), delay root causes (`On Time`, `Carrier / Transit Delay`, `Seller Dispatch Delay`), and vectorized Haversine shipping distance (`48` columns) into `data/processed/olist_sla_metrics.parquet`.
- **Root-Cause Aggregations & Charts (`src/analyze.py`):** Segments breach rates by shipping distance band, English product category (`>= 100` items), seller state (`>= 50` items), and top offending sellers (`>= 50` items), exporting summary CSVs and 4 interactive Plotly HTML charts.
- **Automated Quality Checks (`tests/test_pipeline.py`):** Runs `pytest` checks for unique composite keys, valid chronological dates, non-negative durations, schema/flag consistency, Haversine/missing-GPS behavior, and synthetic `tmp_path` execution.

## How to Run
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Place the 9 Olist CSVs in data/raw/, then run stages in order:
python -m src.ingest
python -m src.transform
python -m src.metrics
python -m src.analyze
pytest -v
