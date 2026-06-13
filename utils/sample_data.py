"""
utils/sample_data.py
====================
Synthetic data generator for pipeline smoke-testing.

Emits the 2015 TLC lat/lon schema (matching the Kaggle elemento dataset)
so the full pipeline path — including schema detection, NYC bounds filter,
and spatial join routing — can be exercised without production data.

For smoke-testing WITHOUT geopandas (no shapefile available), use
generate_sample_tlc_with_location_ids() which directly adds pu/do location
IDs to bypass the spatial join step.

Usage
-----
  python utils/sample_data.py                   # default: 50k trips, 1 month
  python utils/sample_data.py --n-rows 200000 --n-months 3
  python utils/sample_data.py --seed 99 --pre-assign-zones

Output files
------------
  data/raw/tlc/yellow_tripdata_2015-01.csv   (2015 lat/lon schema)
  data/raw/taxi_zone_lookup.csv
  data/raw/weather_nyc_2019.csv
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

N_ZONES = 265
BOROUGHS = ["Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island", "EWR"]
SERVICE_ZONES = ["Boro Zone", "Yellow Zone", "Airports"]

# Realistic NYC bounding box (WGS-84)
NYC_LON_MIN, NYC_LON_MAX = -74.05, -73.75
NYC_LAT_MIN, NYC_LAT_MAX =  40.60,  40.85

# Zone weights — Manhattan-skewed Zipf distribution
_ZONE_IDS = np.arange(1, N_ZONES + 1)
_ZONE_WEIGHTS = 1.0 / np.sqrt(_ZONE_IDS)
_ZONE_WEIGHTS /= _ZONE_WEIGHTS.sum()


# ─────────────────────────────────────────────────────────────────────────────
# TLC TRIP DATA  (2015 lat/lon schema)
# ─────────────────────────────────────────────────────────────────────────────

def generate_sample_tlc(
    output_path: Path,
    n_rows: int = 50_000,
    year: int = 2015,
    month: int = 1,
    rng: np.random.Generator | None = None,
    pre_assign_zones: bool = False,
) -> pd.DataFrame:
    """
    Generate a synthetic TLC CSV in the 2015 lat/lon schema.

    All values pass the pipeline's cleaning filters:
      - trip_distance > 0, fare_amount > 0, passenger_count > 0
      - pickup_lon/lat within NYC bounding box
      - trip duration in [1, 300] minutes
      - timestamps within 2015-{month}

    Parameters
    ----------
    pre_assign_zones : If True, also write pu_location_id / do_location_id
                       columns so the smoke test can skip the spatial join.
                       Real Kaggle data does NOT have these columns.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    # ── Timestamps ─────────────────────────────────────────────────────────
    start_ts = pd.Timestamp(year=year, month=month, day=1)
    end_ts = (start_ts + pd.offsets.MonthEnd(1)).normalize() + pd.Timedelta(hours=23, minutes=59)
    total_seconds = int((end_ts - start_ts).total_seconds())

    pickup_offsets = rng.integers(0, total_seconds, size=n_rows)
    pickup_dts = start_ts + pd.to_timedelta(pickup_offsets, unit="s")

    durations_min = np.clip(rng.exponential(scale=12, size=n_rows), 1.0, 300.0)
    dropoff_dts = pickup_dts + pd.to_timedelta(durations_min * 60, unit="s")

    # ── Spatial (lat/lon within NYC bounds) ─────────────────────────────────
    pu_lon = rng.uniform(NYC_LON_MIN, NYC_LON_MAX, n_rows).astype("float32")
    pu_lat = rng.uniform(NYC_LAT_MIN, NYC_LAT_MAX, n_rows).astype("float32")
    do_lon = rng.uniform(NYC_LON_MIN, NYC_LON_MAX, n_rows).astype("float32")
    do_lat = rng.uniform(NYC_LAT_MIN, NYC_LAT_MAX, n_rows).astype("float32")

    # ── Trip metrics ────────────────────────────────────────────────────────
    trip_distance = np.clip(
        durations_min / 60 * rng.normal(15, 4, n_rows), 0.1, 50.0
    ).astype("float32")

    fare_amount = np.clip(
        2.5 + trip_distance * 2.5 + rng.normal(0, 1.5, n_rows), 2.5, 200.0
    ).astype("float32")

    tip_amount = np.where(
        rng.random(n_rows) > 0.3,
        fare_amount * rng.uniform(0.1, 0.25, n_rows),
        0.0,
    ).astype("float32")

    total_amount = (fare_amount + tip_amount + 0.5 + 0.3).astype("float32")

    df = pd.DataFrame({
        "VendorID":               rng.integers(1, 3, n_rows).astype("int8"),
        "tpep_pickup_datetime":   pickup_dts,
        "tpep_dropoff_datetime":  dropoff_dts,
        "passenger_count":        rng.integers(1, 5, n_rows).astype("int8"),
        "trip_distance":          trip_distance,
        "pickup_longitude":       pu_lon,
        "pickup_latitude":        pu_lat,
        "RatecodeID":             rng.integers(1, 7, n_rows).astype("int8"),
        "store_and_fwd_flag":     rng.choice(["N", "Y"], n_rows, p=[0.97, 0.03]),
        "dropoff_longitude":      do_lon,
        "dropoff_latitude":       do_lat,
        "payment_type":           rng.integers(1, 5, n_rows).astype("int8"),
        "fare_amount":            fare_amount,
        "extra":                  rng.choice([0.0, 0.5, 1.0], n_rows).astype("float32"),
        "mta_tax":                np.full(n_rows, 0.5, dtype="float32"),
        "tip_amount":             tip_amount,
        "tolls_amount":           np.where(rng.random(n_rows) > 0.95, 5.54, 0.0).astype("float32"),
        "improvement_surcharge":  np.full(n_rows, 0.3, dtype="float32"),
        "total_amount":           total_amount,
    })

    # Optional: add pre-assigned zone IDs for no-geopandas smoke testing
    if pre_assign_zones:
        df["PULocationID"] = rng.choice(_ZONE_IDS, n_rows, p=_ZONE_WEIGHTS).astype("int16")
        df["DOLocationID"] = rng.choice(_ZONE_IDS, n_rows, p=_ZONE_WEIGHTS).astype("int16")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info("Wrote %d synthetic trips (2015 schema) → %s", n_rows, output_path)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# ZONE LOOKUP
# ─────────────────────────────────────────────────────────────────────────────

def generate_zone_lookup(output_path: Path) -> pd.DataFrame:
    """Generate a 265-row taxi_zone_lookup.csv."""
    rng = np.random.default_rng(0)
    borough_dist = [0.35, 0.25, 0.20, 0.12, 0.05, 0.03]
    boroughs = rng.choice(BOROUGHS, size=N_ZONES, p=borough_dist)
    service_zone_map = {
        "Manhattan": "Yellow Zone", "Brooklyn": "Boro Zone",
        "Queens": "Boro Zone", "Bronx": "Boro Zone",
        "Staten Island": "Boro Zone", "EWR": "Airports",
    }
    df = pd.DataFrame({
        "LocationID":   _ZONE_IDS,
        "Borough":      boroughs,
        "Zone":         [f"Zone_{i}" for i in _ZONE_IDS],
        "service_zone": [service_zone_map[b] for b in boroughs],
    })
    df.loc[df["LocationID"].isin([1, 132, 138]), "service_zone"] = "Airports"
    df.loc[df["LocationID"].isin([1, 132, 138]), "Borough"] = "Queens"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info("Wrote zone lookup (%d zones) → %s", len(df), output_path)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# WEATHER
# ─────────────────────────────────────────────────────────────────────────────

def generate_weather(output_path: Path, year: int = 2015) -> pd.DataFrame:
    """Generate 8760 hourly weather records (one full year)."""
    rng = np.random.default_rng(7)
    hours = pd.date_range(start=f"{year}-01-01 00:00", end=f"{year}-12-31 23:00", freq="h")
    n = len(hours)
    day_of_year = hours.dayofyear
    hour_of_day = hours.hour
    annual_cycle = -np.cos(2 * np.pi * day_of_year / 365) * 30
    daily_cycle  = -np.cos(2 * np.pi * hour_of_day / 24) * 8
    temp_f = (52 + annual_cycle + daily_cycle + rng.normal(0, 4, n)).astype("float32")
    precip_in = np.where(rng.random(n) > 0.85, rng.exponential(0.05, n), 0.0).astype("float32")
    conditions = np.where(precip_in > 0.1, "Rain", np.where(temp_f < 32, "Snow/Ice", "Clear"))
    df = pd.DataFrame({
        "datetime":      hours,
        "temp_f":        temp_f,
        "precip_in":     precip_in,
        "wind_mph":      np.clip(rng.exponential(8, n), 0, 60).astype("float32"),
        "visibility_mi": np.clip(10 - precip_in * 20, 0.5, 10).astype("float32"),
        "condition":     conditions,
    })
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info("Wrote %d hourly weather records → %s", len(df), output_path)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate synthetic 2015-schema TLC data")
    p.add_argument("--n-rows",          type=int, default=50_000)
    p.add_argument("--n-months",        type=int, default=1)
    p.add_argument("--seed",            type=int, default=42)
    p.add_argument("--out-dir",         type=Path, default=Path("data/raw"))
    p.add_argument("--pre-assign-zones", action="store_true", default=False,
                   help="Add PULocationID/DOLocationID cols to bypass spatial join in smoke tests")
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
    args = _parse_args()
    rng = np.random.default_rng(args.seed)

    generate_zone_lookup(args.out_dir / "taxi_zone_lookup.csv")
    generate_weather(args.out_dir / "weather_nyc_2015.csv", year=2015)

    for month in range(1, min(args.n_months, 12) + 1):
        generate_sample_tlc(
            output_path=args.out_dir / "tlc" / f"yellow_tripdata_2015-{month:02d}.csv",
            n_rows=args.n_rows,
            year=2015,
            month=month,
            rng=rng,
            pre_assign_zones=args.pre_assign_zones,
        )

    print("\nDone.")
    if args.pre_assign_zones:
        print("  WARNING: CSVs contain pre-assigned zone IDs (not real 2015 schema).")
        print("  Schema detector will see lat/lon columns and route through spatial join.")
        print("  For a full no-spatial-join smoke test, patch the schema manually.")
    else:
        print("  Run with real shapefile: python run_pipeline.py --skip-weather")


if __name__ == "__main__":
    main()
