# NYC Taxi Demand Forecasting & Surge Pricing Intelligence Engine

A production-grade data pipeline and analytics dashboard for the [NYC TLC Yellow Taxi 2015 dataset](https://www.kaggle.com/datasets/elemento/nyc-yellow-taxi-trip-data) (~55 M rows, ~8 GB). Demonstrates senior-level pandas/NumPy data engineering with a full Next.js visualization frontend.

---

## Architecture

```
Raw CSVs (2015, lat/lon schema)
        │
        ▼
┌─────────────────────┐
│  Chunked Ingestion  │  PyArrow engine · explicit dtype contracts
│  + Cleaning         │  500k rows/chunk · 82% RAM reduction
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│  Schema Detection   │  Auto-detects LATLON vs LOCATIONID schema
│  + Normalization    │  Unified internal column contract
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│  Spatial Join       │  GeoPandas R-tree · point-in-polygon
│  (lat/lon → zones)  │  lon/lat → PULocationID (265 TLC zones)
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│  Zone Enrichment    │  Borough · Zone · Service Zone lookup merge
│                     │  Post-merge categorical compression (−95% RAM)
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│  Demand Feature     │  GroupBy zone×date×hour · rolling 7d · EWM
│  Matrix             │  Lag features · Surge pressure index
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│  Weather Join       │  Hourly NOAA · ffill imputation (no leakage)
└──────────┬──────────┘
           │
           ▼
   Parquet output (~25 cols)
```

---

## Memory Performance

| Mode | Peak RAM | Load Time |
|------|----------|-----------|
| Naive (`pd.read_csv`, default dtypes) | ~26 GB | ~10 min |
| Optimized (chunked + PyArrow + float32 + nullable int) | ~4.7 GB | ~3 min |
| **Savings** | **82% reduction** | **3× faster** |

---

## Quick Start

### 1. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure Kaggle API

```bash
# Download your API token from https://www.kaggle.com/settings → API
mkdir -p ~/.kaggle
mv ~/Downloads/kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
```

### 3. Download data

```bash
python download_data.py
# Downloads ~8 GB of CSVs + TLC zone shapefile
```

### 4. Run the pipeline

```bash
python run_pipeline.py
# Output: data/processed/demand_feature_matrix.parquet
```

### 5. Generate frontend summary + launch dashboard

```bash
python utils/generate_summary.py
cd frontend && npm install && npm run dev
# Open http://localhost:3000
```

---

## Pipeline CLI

```
python run_pipeline.py [OPTIONS]

Options:
  --data-dir        PATH   Directory with yellow_tripdata_*.csv  [data/raw/tlc]
  --zone-lookup     PATH   taxi_zone_lookup.csv path             [data/raw/taxi_zone_lookup.csv]
  --shapefile-dir   PATH   TLC zone shapefile directory          [auto-detected]
  --weather         PATH   Hourly weather CSV                    [data/raw/weather_nyc_2015.csv]
  --output          PATH   Output Parquet path                   [data/processed/demand_feature_matrix.parquet]
  --chunksize       INT    Rows per ingestion chunk              [500000]
  --skip-weather           Skip weather join
  --year-min        DATE   Pickup timestamp lower bound          [2015-01-01]
  --year-max        DATE   Pickup timestamp upper bound          [2015-12-31]
```

---

## Project Structure

```
nyc_taxi_eda/
├── pipeline/
│   ├── schema.py        # Schema detection + column normalization
│   ├── ingestion.py     # Chunked CSV reader + cleaning (PyArrow)
│   ├── spatial.py       # Point-in-polygon spatial join (GeoPandas)
│   ├── enrichment.py    # Zone lookup merge + categorical compression
│   ├── features.py      # Demand feature matrix (rolling/lag/surge)
│   ├── weather.py       # NOAA weather join + ffill imputation
│   └── orchestrator.py  # Full pipeline orchestration
├── utils/
│   ├── sample_data.py      # Synthetic 2015-schema data generator
│   └── generate_summary.py # Parquet → frontend JSON
├── frontend/               # Next.js 14 dashboard
│   └── app/page.tsx        # Full analytics dashboard
├── download_data.py     # Kaggle + shapefile downloader
├── run_pipeline.py      # CLI entry point
└── requirements.txt
```

---

## Feature Matrix Output

25 columns per `(pu_location_id, pickup_date, pickup_hour)` row:

| Feature | Description |
|---------|-------------|
| `trip_count` | Hourly pickup demand |
| `avg_fare` | Mean fare amount |
| `total_revenue` | Sum of total_amount |
| `rolling_7d_mean_demand` | 168-hour rolling mean (1 full week) |
| `rolling_7d_std_demand` | 168-hour rolling std |
| `ewm_demand_24h` | EWM momentum, span=24 |
| `lag_168h_demand` | Demand at same hour 1 week prior |
| `lag_24h_demand` | Demand at same hour yesterday |
| `surge_pressure_index` | Z-score vs rolling baseline |
| `is_surge` | Boolean: surge_pressure_index ≥ 2σ |
| `revenue_tier` | Equal-frequency quintile (low → high) |
| `temp_f`, `precip_in`, `wind_mph` | Hourly NOAA weather |

---

## Dataset

**Source:** [NYC TLC Yellow Taxi 2015 — Kaggle (elemento)](https://www.kaggle.com/datasets/elemento/nyc-yellow-taxi-trip-data)

The 2015 dataset uses the **lat/lon schema** (pre-2017 TLC format), requiring a spatial join to assign zone IDs. This pipeline handles both the 2015 lat/lon schema and the 2017+ LocationID schema automatically via `pipeline/schema.py`.

---

## Tech Stack

| Layer | Libraries |
|-------|-----------|
| Data ingestion | `pandas 2.x`, `pyarrow 14+` |
| Spatial join | `geopandas 0.14+`, `shapely 2+` |
| Feature engineering | `numpy 1.26+`, `pandas` rolling/resample |
| Output | Parquet via PyArrow |
| Frontend | Next.js 14, Recharts, Tailwind CSS, TypeScript |

---

## Development (no real data)

Generate synthetic 2015-schema data and run the full pipeline:

```bash
python utils/sample_data.py --n-rows 50000 --n-months 12
python utils/generate_summary.py --synthetic
cd frontend && npm run dev
```
