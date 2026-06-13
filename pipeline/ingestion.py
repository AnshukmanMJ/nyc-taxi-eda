"""
pipeline/ingestion.py
=====================
Chunked, dtype-contracted ingestion of NYC TLC trip CSVs.

PyArrow is a hard dependency — it is 3-5x faster than the C engine on
float-heavy files and is required for correct Parquet round-trips.
Install with: pip install pyarrow>=14.0.0

Supports both TLC schemas automatically via pipeline.schema:
  - SCHEMA_LATLON     (2015 Kaggle dataset): lat/lon coordinate columns
  - SCHEMA_LOCATIONID (2017+ TLC open data): integer zone ID columns

All columns are renamed to the internal contract (see pipeline/schema.py)
before yielding so downstream modules need zero branching on schema variant.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

try:
    import pyarrow  # noqa: F401
except ImportError:
    raise ImportError(
        "pyarrow is required for this pipeline.\n"
        "  pip install 'pyarrow>=14.0.0'\n"
        "PyArrow provides 3-5x faster CSV parsing and is needed for "
        "Parquet output with correct dtype preservation."
    )

from pipeline.schema import (
    NYC_LAT_MAX, NYC_LAT_MIN, NYC_LON_MAX, NYC_LON_MIN,
    TLCSchema,
    columns_to_parse_dates,
    detect_schema,
    dtype_map_for,
    normalize_columns,
)

logger = logging.getLogger(__name__)

# Temporal bounds for 2015 dataset (Kaggle elemento dataset)
_YEAR_MIN = "2015-01-01"
_YEAR_MAX = "2015-12-31"
_DROPOFF_MAX = "2016-01-01"


# ─────────────────────────────────────────────────────────────────────────────
# PUBLIC API
# ─────────────────────────────────────────────────────────────────────────────

def stream_tlc_chunks(
    filepath: Path,
    chunksize: int = 500_000,
    year_min: str = _YEAR_MIN,
    year_max: str = _YEAR_MAX,
    dropoff_max: str = _DROPOFF_MAX,
) -> Iterator[pd.DataFrame]:
    """
    Yield cleaned, normalized chunks from a single TLC monthly CSV.

    Schema is auto-detected from the file header. Each chunk is:
      1. Read with explicit dtypes (no inference pass)
      2. Cleaned + derived columns added
      3. Columns renamed to internal contract
      4. Yielded — caller never accumulates dirty rows

    Parameters
    ----------
    filepath    : Path to a yellow_tripdata_YYYY-MM.csv file
    chunksize   : Rows per chunk. 500 k ≈ 150–250 MB RAM/chunk for 2015 schema.
    year_min    : Inclusive lower bound for pickup_ts filtering
    year_max    : Inclusive upper bound for pickup_ts filtering
    dropoff_max : Inclusive upper bound for dropoff_ts filtering
    """
    schema = detect_schema(filepath)
    dtype_map = dtype_map_for(schema)
    parse_dates = columns_to_parse_dates(schema)

    logger.debug("  Schema: %s", schema.name)

    try:
        reader = pd.read_csv(
            filepath,
            dtype=dtype_map,
            parse_dates=parse_dates,
            engine="pyarrow",       # hard requirement — no fallback
            chunksize=chunksize,
            on_bad_lines="skip",    # log-and-continue; TLC data has occasional bad rows
        )
    except Exception as exc:
        logger.error("Failed to open %s: %s", filepath.name, exc)
        return

    for i, chunk in enumerate(reader):
        # Rename to internal contract first so _clean_chunk uses stable names
        chunk = normalize_columns(chunk, schema)
        cleaned = _clean_chunk(chunk, schema, year_min, year_max, dropoff_max)
        if cleaned is not None and not cleaned.empty:
            logger.debug("  chunk %d: %d rows retained", i, len(cleaned))
            yield cleaned


# ─────────────────────────────────────────────────────────────────────────────
# CLEANING PASS  (operates on internally-named columns)
# ─────────────────────────────────────────────────────────────────────────────

def _clean_chunk(
    df: pd.DataFrame,
    schema: TLCSchema,
    year_min: str,
    year_max: str,
    dropoff_max: str,
) -> pd.DataFrame | None:
    """
    Vectorized cleaning pass — no row-level loops.

    For LATLON schema:
      - NYC bounding-box filter replaces LocationID notna check
      - Physically impossible lat/lon values filtered first (saves sjoin work)

    For LOCATIONID schema:
      - Standard LocationID notna checks retained

    Derived columns added (same for both schemas):
      pickup_hour, pickup_dow, pickup_date, is_weekend,
      trip_minutes, speed_mph
    """
    if df.empty:
        return None

    # ── 1. Temporal bounds ──────────────────────────────────────────────────
    df = df[
        df["pickup_ts"].between(year_min, year_max)
        & df["dropoff_ts"].between(year_min, dropoff_max)
    ]
    if df.empty:
        return None

    # ── 2. Physical validity ────────────────────────────────────────────────
    validity_mask = (
        (df["trip_distance"] > 0.0)
        & (df["fare_amount"] > 0.0)
        & (df["passenger_count"] > 0)
    )

    if schema == TLCSchema.LATLON:
        # Pre-filter to NYC bounding box — dramatically reduces sjoin work
        # by removing rows with clearly invalid GPS coordinates
        validity_mask &= (
            df["pu_lon"].between(NYC_LON_MIN, NYC_LON_MAX)
            & df["pu_lat"].between(NYC_LAT_MIN, NYC_LAT_MAX)
            & df["do_lon"].between(NYC_LON_MIN, NYC_LON_MAX)
            & df["do_lat"].between(NYC_LAT_MIN, NYC_LAT_MAX)
        )
    else:
        validity_mask &= (
            df["pu_location_id"].notna()
            & df["do_location_id"].notna()
        )

    df = df[validity_mask]
    if df.empty:
        return None

    # ── 3. Derived temporal columns ─────────────────────────────────────────
    df = df.copy()  # avoid SettingWithCopyWarning on filtered slice
    dt = df["pickup_ts"]
    df["pickup_hour"] = dt.dt.hour.astype("Int8")
    df["pickup_dow"]  = dt.dt.dayofweek.astype("Int8")   # 0=Mon, 6=Sun
    df["pickup_date"] = dt.dt.normalize()
    df["is_weekend"]  = (df["pickup_dow"] >= 5).astype("Int8")

    # ── 4. Trip duration ────────────────────────────────────────────────────
    df["trip_minutes"] = (
        (df["dropoff_ts"] - df["pickup_ts"])
        .dt.total_seconds()
        .div(60)
        .astype("float32")
    )
    df = df[(df["trip_minutes"] >= 1.0) & (df["trip_minutes"] <= 300.0)]
    if df.empty:
        return None

    # ── 5. Speed (mph) ──────────────────────────────────────────────────────
    df["speed_mph"] = np.where(
        df["trip_minutes"] > 0,
        (df["trip_distance"] / df["trip_minutes"] * 60).astype("float32"),
        np.float32(0.0),
    ).astype("float32")

    return df.reset_index(drop=True)
