# NYC Taxi Demand Forecasting & Surge Pricing Intelligence Engine

> A production-grade data pipeline and analytics dashboard built on the NYC TLC Yellow Taxi 2015 dataset (~55 M rows, ~8 GB) — covering chunked ingestion, spatial zone assignment, demand feature engineering, weather enrichment, and surge pricing detection.

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=flat&logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-2.x-150458?style=flat&logo=pandas&logoColor=white)
![GeoPandas](https://img.shields.io/badge/GeoPandas-0.14+-188f1a?style=flat)
![Next.js](https://img.shields.io/badge/Next.js-14-black?style=flat&logo=next.js&logoColor=white)
![Recharts](https://img.shields.io/badge/Recharts-2.x-22d3ee?style=flat)
![Tailwind](https://img.shields.io/badge/Tailwind-3.x-38bdf8?style=flat&logo=tailwindcss&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green?style=flat)

---

## Overview

End-to-end demand forecasting project that takes 55 M raw NYC taxi trips through a six-stage Python pipeline, then surfaces the results in an interactive dashboard. The pipeline processes data in 500k-row PyArrow chunks — cutting peak RAM from ~26 GB to ~4.7 GB — and handles the pre-2017 lat/lon schema via a GeoPandas spatial join before any feature engineering begins.

The project answers: *"Where, when, and why does taxi demand surge across New York City — and how do you build a pipeline rigorous enough to process 8 GB of GPS-tagged trip records without running out of memory?"*

(P.S. This has been a proper end-to-end project focused on writing correct, memory-efficient pandas code rather than rushing to conclusions. The chunking strategy, dtype contracts, and spatial join routing were deliberate engineering choices informed by the constraints of the real 55 M row dataset. Open to feedback on feature engineering choices or dashboard layout.)

---

## Pipeline Stages

| Stage | Module | What it does |
|---|---|---|
| **1 — Ingest & clean** | `pipeline/ingestion.py` | Reads CSVs in 500k-row PyArrow chunks; enforces explicit dtype contracts; filters invalid GPS coords, zero fares, and out-of-range timestamps |
| **2 — Schema detection** | `pipeline/schema.py` | Auto-detects LATLON (2015 Kaggle) vs LOCATIONID (2017+ TLC) schema from file header; normalises to unified internal column contract |
| **3 — Spatial join** | `pipeline/spatial.py` | GeoPandas R-tree point-in-polygon join assigns PULocationID / DOLocationID from raw lat/lon; 263-polygon NYC zone shapefile |
| **4 — Zone enrichment** | `pipeline/enrichment.py` | Merges Borough, Zone, and Service Zone from `taxi_zone_lookup.csv`; categorical compression cuts post-merge RAM by ~95% |
| **5 — Feature engineering** | `pipeline/features.py` | GroupBy zone×date×hour; rolling 7-day mean/std; EWM momentum; lag-24h and lag-168h demand; surge pressure Z-score; revenue quintile tiers |
| **6 — Weather join** | `pipeline/weather.py` | Hourly NOAA weather merge on pickup hour; forward-fill imputation to avoid look-ahead leakage |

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

## Features

- **Chunked PyArrow ingestion** — 500k-row chunks with explicit dtype contracts; 82% peak RAM reduction vs naive `pd.read_csv`
- **Dual-schema support** — auto-detects 2015 lat/lon vs 2017+ LocationID schema; single normalisation pass before any downstream module
- **GeoPandas spatial join** — R-tree accelerated point-in-polygon assigns zone IDs from raw GPS coordinates across 263 NYC taxi zones
- **Categorical compression** — post-merge `category` encoding on Borough/Zone columns cuts RAM by ~95% per column
- **Surge pressure index** — Z-score of hourly demand vs 7-day rolling baseline; `is_surge` flag at ≥2σ
- **Temporal lag features** — lag-24h and lag-168h (same hour, day prior and week prior) for time-series modelling readiness
- **Weather enrichment** — hourly NOAA merge with forward-fill imputation; no look-ahead leakage
- **Interactive Next.js dashboard** — zone and time filters applied across all charts; dark-themed, fully responsive

---

## Memory Performance

| Mode | Peak RAM | Load Time |
|---|---|---|
| Naive (`pd.read_csv`, default dtypes) | ~26 GB | ~10 min |
| Optimised (chunked + PyArrow + float32 + nullable int) | ~4.7 GB | ~3 min |
| **Savings** | **82% reduction** | **3× faster** |

---

## Tech Stack

| Layer | Technology |
|---|---|
| Data ingestion | Python 3.9+, pandas 2.x, PyArrow 14+ |
| Spatial join | GeoPandas 0.14+, Shapely 2+ |
| Feature engineering | NumPy 2.x, pandas rolling/resample |
| Output | Parquet via PyArrow |
| Frontend | Next.js 14, TypeScript |
| Charts | Recharts 2.x |
| Styling | Tailwind CSS 3.x |

---

## Project Structure

```
nyc_taxi_eda/
├── pipeline/
│   ├── schema.py           # Schema detection + column normalisation
│   ├── ingestion.py        # Chunked CSV reader + cleaning (PyArrow)
│   ├── spatial.py          # Point-in-polygon spatial join (GeoPandas)
│   ├── enrichment.py       # Zone lookup merge + categorical compression
│   ├── features.py         # Demand feature matrix (rolling/lag/surge)
│   ├── weather.py          # NOAA weather join + ffill imputation
│   └── orchestrator.py     # Full pipeline orchestration
├── utils/
│   ├── sample_data.py      # Synthetic 2015-schema data generator (CI/smoke tests)
│   └── generate_summary.py # Parquet → frontend JSON
├── frontend/               # Next.js 14 dashboard
│   └── app/page.tsx        # Full analytics dashboard
├── download_data.py        # Kaggle + shapefile downloader
├── run_pipeline.py         # CLI entry point
└── requirements.txt
```

---

## Quick Start

### Prerequisites

- Python 3.9+
- Node.js 18+
- Kaggle API token at `~/.kaggle/kaggle.json` ([get it here](https://www.kaggle.com/settings))

### 1 — Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2 — Download data

```bash
python download_data.py
# Downloads ~8 GB of CSVs + TLC zone shapefile
```

### 3 — Run the pipeline

```bash
python run_pipeline.py
# Output: data/processed/demand_feature_matrix.parquet
```

### 4 — Generate frontend summary + launch dashboard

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

## Engineered Features

| Feature | dtype | Method | Description |
|---|---|---|---|
| `trip_count` | `int32` | `groupby().size()` | Hourly pickup demand per zone |
| `avg_fare` | `float32` | `groupby().mean()` | Mean fare amount per zone-hour |
| `total_revenue` | `float32` | `groupby().sum()` | Sum of total_amount per zone-hour |
| `rolling_7d_mean_demand` | `float32` | `.rolling(168).mean()` | 168-hour rolling mean demand |
| `rolling_7d_std_demand` | `float32` | `.rolling(168).std()` | 168-hour rolling std demand |
| `ewm_demand_24h` | `float32` | `.ewm(span=24).mean()` | EWM momentum, span=24 hours |
| `lag_168h_demand` | `float32` | `.shift(168)` | Demand at same hour 1 week prior |
| `lag_24h_demand` | `float32` | `.shift(24)` | Demand at same hour yesterday |
| `surge_pressure_index` | `float32` | Z-score vs rolling baseline | Standardised demand deviation |
| `is_surge` | `bool` | `surge_pressure_index >= 2` | Surge flag at ≥2σ above baseline |
| `revenue_tier` | `category` | `pd.qcut(..., q=5)` | Equal-frequency quintile (low → high) |

---

## Dataset

**Source:** [NYC TLC Yellow Taxi 2015 — Kaggle (elemento)](https://www.kaggle.com/datasets/elemento/nyc-yellow-taxi-trip-data)

The 2015 dataset uses the **lat/lon schema** (pre-2017 TLC format) — raw GPS coordinates with no zone IDs — requiring a spatial join to assign pickup and dropoff zones. The pipeline handles both the 2015 lat/lon schema and the 2017+ LocationID schema automatically via `pipeline/schema.py`.

---

## Development (without downloading 8 GB)

Generate synthetic 2015-schema data and run the full pipeline locally:

```bash
python utils/sample_data.py --n-rows 50000 --n-months 12
python run_pipeline.py --skip-weather
python utils/generate_summary.py
cd frontend && npm run dev
```

---

## License

MIT
