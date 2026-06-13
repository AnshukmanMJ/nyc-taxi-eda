"""
run_pipeline.py
===============
CLI entry point for the NYC TLC demand forecasting pipeline.

Quick start
-----------
  # 1. Install dependencies
  pip install -r requirements.txt

  # 2. Download data (requires ~/.kaggle/kaggle.json)
  python download_data.py

  # 3. Run the pipeline
  python run_pipeline.py

Custom paths / options
----------------------
  python run_pipeline.py \\
      --data-dir  data/raw/tlc \\
      --zone-lookup data/raw/taxi_zone_lookup.csv \\
      --shapefile-dir data/raw/taxi_zones \\
      --weather   data/raw/weather_nyc_2019.csv \\
      --output    data/processed/demand_feature_matrix.parquet

  # Without weather file:
  python run_pipeline.py --skip-weather

  # Lower memory usage (smaller chunks):
  python run_pipeline.py --chunksize 200000 --skip-weather
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from pipeline.orchestrator import run_pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stdout,
)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="NYC TLC Demand Forecasting Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data-dir",       type=Path, default=Path("data/raw/tlc"))
    p.add_argument("--zone-lookup",    type=Path, default=Path("data/raw/taxi_zone_lookup.csv"))
    p.add_argument("--shapefile-dir",  type=Path, default=None,
                   help="Path to taxi_zones/ directory (auto-detected if omitted)")
    p.add_argument("--weather",        type=Path, default=Path("data/raw/weather_nyc_2019.csv"))
    p.add_argument("--output",         type=Path,
                   default=Path("data/processed/demand_feature_matrix.parquet"))
    p.add_argument("--chunksize",      type=int, default=500_000,
                   help="Rows per ingestion chunk (reduce to lower peak RAM)")
    p.add_argument("--skip-weather",   action="store_true", default=False)
    p.add_argument("--year-min",       type=str, default="2015-01-01",
                   help="Inclusive lower bound for pickup timestamp filter")
    p.add_argument("--year-max",       type=str, default="2015-12-31",
                   help="Inclusive upper bound for pickup timestamp filter")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    run_pipeline(
        data_dir      = args.data_dir,
        zone_lookup   = args.zone_lookup,
        weather_file  = args.weather,
        output_path   = args.output,
        shapefile_dir = args.shapefile_dir,
        chunksize     = args.chunksize,
        skip_weather  = args.skip_weather,
        year_min      = args.year_min,
        year_max      = args.year_max,
        dropoff_max   = str(int(args.year_max[:4]) + 1) + args.year_max[4:],
    )


if __name__ == "__main__":
    main()
