"""
pipeline/schema.py
==================
Schema detection and column-contract normalization for TLC trip CSVs.

The TLC data has two distinct schemas depending on year:

  ┌─────────────────────────────────────────────────────────────────┐
  │  SCHEMA_LATLON   (pre-2017, e.g. 2015 Kaggle dataset)          │
  │  Location represented as float coordinates:                      │
  │    pickup_longitude, pickup_latitude                             │
  │    dropoff_longitude, dropoff_latitude                           │
  │  NO PULocationID / DOLocationID columns                         │
  ├─────────────────────────────────────────────────────────────────┤
  │  SCHEMA_LOCATIONID  (2017+, NYC TLC Open Data)                  │
  │  Location represented as zone IDs:                              │
  │    PULocationID, DOLocationID  (int, 1–265)                     │
  │  NO latitude / longitude columns                                │
  └─────────────────────────────────────────────────────────────────┘

After detection, normalize() renames columns to a single internal contract
so downstream modules (ingestion, enrichment, features) need zero branching.

Internal contract column names
-------------------------------
  pickup_ts, dropoff_ts           — parsed datetime
  pu_lon, pu_lat                  — float32 (NaN for SCHEMA_LOCATIONID)
  do_lon, do_lat                  — float32 (NaN for SCHEMA_LOCATIONID)
  pu_location_id, do_location_id  — Int16  (NaN for SCHEMA_LATLON until spatial join)
  vendor_id, passenger_count, trip_distance, rate_code,
  store_fwd, payment_type, fare_amount, extra, mta_tax,
  tip_amount, tolls_amount, improvement_surcharge, total_amount,
  congestion_surcharge            — typed per DTYPE_MAP below
"""
from __future__ import annotations

from enum import Enum, auto
from pathlib import Path
from typing import Literal

import pandas as pd


class TLCSchema(Enum):
    LATLON     = auto()   # 2015-style: lat/lon coordinates
    LOCATIONID = auto()   # 2017+: integer zone IDs


# ─────────────────────────────────────────────────────────────────────────────
# DTYPE MAPS  (per-schema; applied during pd.read_csv)
# ─────────────────────────────────────────────────────────────────────────────

# Columns common to both schemas
_COMMON_DTYPES: dict[str, str] = {
    "VendorID":               "Int8",
    "passenger_count":        "Int8",
    "RatecodeID":             "Int8",
    "store_and_fwd_flag":     "category",
    "payment_type":           "Int8",
    "trip_distance":          "float32",
    "fare_amount":            "float32",
    "extra":                  "float32",
    "mta_tax":                "float32",
    "tip_amount":             "float32",
    "tolls_amount":           "float32",
    "improvement_surcharge":  "float32",
    "total_amount":           "float32",
}

DTYPE_MAP_LATLON: dict[str, str] = {
    **_COMMON_DTYPES,
    "pickup_longitude":   "float32",
    "pickup_latitude":    "float32",
    "dropoff_longitude":  "float32",
    "dropoff_latitude":   "float32",
    # 2015 data does not have congestion_surcharge — omit so read_csv
    # doesn't error on a missing column
}

DTYPE_MAP_LOCATIONID: dict[str, str] = {
    **_COMMON_DTYPES,
    "PULocationID":          "Int16",
    "DOLocationID":          "Int16",
    "congestion_surcharge":  "float32",
}

PARSE_DATES = ["tpep_pickup_datetime", "tpep_dropoff_datetime"]

# NYC bounding box — used to pre-filter lat/lon rows before spatial join
NYC_LON_MIN, NYC_LON_MAX = -74.26, -73.70
NYC_LAT_MIN, NYC_LAT_MAX =  40.48,  40.93


# ─────────────────────────────────────────────────────────────────────────────
# DETECTION
# ─────────────────────────────────────────────────────────────────────────────

def detect_schema(filepath: Path) -> TLCSchema:
    """
    Inspect the CSV header (first line only) to determine schema variant.

    Reads exactly one line — no data rows loaded.
    """
    with open(filepath, "r", encoding="utf-8", errors="replace") as fh:
        header = fh.readline().strip().lower()

    if "pickup_longitude" in header or "pickup_latitude" in header:
        return TLCSchema.LATLON
    if "pulocationid" in header:
        return TLCSchema.LOCATIONID

    # Ambiguous header — inspect a small sample
    sample = pd.read_csv(filepath, nrows=5)
    cols = set(sample.columns.str.lower())
    if "pulocationid" in cols:
        return TLCSchema.LOCATIONID
    if "pickup_longitude" in cols or "pickup_latitude" in cols:
        return TLCSchema.LATLON

    raise ValueError(
        f"Cannot determine TLC schema for {filepath.name}. "
        "Expected either lat/lon columns or PULocationID/DOLocationID."
    )


def dtype_map_for(schema: TLCSchema) -> dict[str, str]:
    """Return the appropriate dtype map for a given schema."""
    if schema == TLCSchema.LATLON:
        return DTYPE_MAP_LATLON
    return DTYPE_MAP_LOCATIONID


def columns_to_parse_dates(schema: TLCSchema) -> list[str]:
    """Datetime columns — same for both schemas."""
    return PARSE_DATES


# ─────────────────────────────────────────────────────────────────────────────
# NORMALIZATION  (rename to internal contract post-read)
# ─────────────────────────────────────────────────────────────────────────────

# Maps original CSV column names → internal contract names
_RENAME_LATLON: dict[str, str] = {
    "tpep_pickup_datetime":   "pickup_ts",
    "tpep_dropoff_datetime":  "dropoff_ts",
    "VendorID":               "vendor_id",
    "passenger_count":        "passenger_count",
    "trip_distance":          "trip_distance",
    "RatecodeID":             "rate_code",
    "store_and_fwd_flag":     "store_fwd",
    "pickup_longitude":       "pu_lon",
    "pickup_latitude":        "pu_lat",
    "dropoff_longitude":      "do_lon",
    "dropoff_latitude":       "do_lat",
    "payment_type":           "payment_type",
    "fare_amount":            "fare_amount",
    "extra":                  "extra",
    "mta_tax":                "mta_tax",
    "tip_amount":             "tip_amount",
    "tolls_amount":           "tolls_amount",
    "improvement_surcharge":  "improvement_surcharge",
    "total_amount":           "total_amount",
}

_RENAME_LOCATIONID: dict[str, str] = {
    "tpep_pickup_datetime":   "pickup_ts",
    "tpep_dropoff_datetime":  "dropoff_ts",
    "VendorID":               "vendor_id",
    "passenger_count":        "passenger_count",
    "trip_distance":          "trip_distance",
    "RatecodeID":             "rate_code",
    "store_and_fwd_flag":     "store_fwd",
    "PULocationID":           "pu_location_id",
    "DOLocationID":           "do_location_id",
    "payment_type":           "payment_type",
    "fare_amount":            "fare_amount",
    "extra":                  "extra",
    "mta_tax":                "mta_tax",
    "tip_amount":             "tip_amount",
    "tolls_amount":           "tolls_amount",
    "improvement_surcharge":  "improvement_surcharge",
    "total_amount":           "total_amount",
    "congestion_surcharge":   "congestion_surcharge",
}


def normalize_columns(df: pd.DataFrame, schema: TLCSchema) -> pd.DataFrame:
    """
    Rename raw CSV columns to the internal contract.

    Only renames columns that are present — extra/unknown columns pass through
    unchanged so the function is forward-compatible with new TLC fields.
    """
    rename_map = _RENAME_LATLON if schema == TLCSchema.LATLON else _RENAME_LOCATIONID
    # Only rename columns that actually exist in this chunk
    present_renames = {k: v for k, v in rename_map.items() if k in df.columns}
    return df.rename(columns=present_renames)
