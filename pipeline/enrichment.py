"""
pipeline/enrichment.py
======================
Zone metadata enrichment: assigns borough/zone/service_zone columns.

Handles both schemas transparently:

  LATLON schema (2015)
    → spatial.assign_location_ids() runs first to derive pu_location_id
      and do_location_id from (lon, lat) via point-in-polygon join
    → then standard lookup-table merge on those IDs
    → lat/lon columns are dropped post-enrichment (not needed downstream)

  LOCATIONID schema (2017+)
    → pu_location_id / do_location_id already present in the chunk
    → goes straight to lookup-table merge (no spatial join needed)

Categorical casting design note
--------------------------------
Casting to category happens AFTER the merge, not before.
If you cast borough/zone strings to category per monthly file, each file
builds its own independent vocabulary.  Concatenating across months then
raises: ValueError: categories must match existing categories exactly.
Post-merge casting derives a single unified vocabulary from the complete frame.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from pipeline.schema import TLCSchema

logger = logging.getLogger(__name__)

_CAT_COLS = [
    "pu_borough", "pu_zone", "pu_service_zone",
    "do_borough", "do_zone", "do_service_zone",
]


def enrich_with_zone_metadata(
    df: pd.DataFrame,
    schema: TLCSchema,
    zone_lookup_path: Path,
    shapefile_dir: Path | None = None,
) -> pd.DataFrame:
    """
    Add borough / zone / service_zone columns for pickup and dropoff locations.

    For LATLON schema, shapefile_dir must be provided and is used to run
    the spatial join before the lookup-table merge.

    Parameters
    ----------
    df               : Cleaned TLC chunk (output of ingestion._clean_chunk)
    schema           : Detected schema for this file
    zone_lookup_path : Path to taxi_zone_lookup.csv (265 rows)
    shapefile_dir    : Required for LATLON schema; directory containing .shp file
    """
    # ── Step 1: Spatial join (lat/lon schema only) ──────────────────────────
    if schema == TLCSchema.LATLON:
        if shapefile_dir is None:
            raise ValueError(
                "shapefile_dir is required for LATLON schema enrichment. "
                "Run download_data.py to fetch data/raw/taxi_zones/."
            )
        from pipeline.spatial import assign_location_ids
        df = assign_location_ids(df, shapefile_dir)

    # ── Step 2: Lookup-table merge ──────────────────────────────────────────
    df = _merge_zone_lookup(df, zone_lookup_path)

    # ── Step 3: Drop lat/lon columns (no longer needed after enrichment) ────
    if schema == TLCSchema.LATLON:
        df = df.drop(
            columns=[c for c in ("pu_lon", "pu_lat", "do_lon", "do_lat") if c in df.columns]
        )

    return df


# ─────────────────────────────────────────────────────────────────────────────
# INTERNALS
# ─────────────────────────────────────────────────────────────────────────────

def _merge_zone_lookup(df: pd.DataFrame, zone_lookup_path: Path) -> pd.DataFrame:
    """
    Left-join zone metadata (borough, zone name, service zone) onto both
    pickup and dropoff location IDs.

    Both pu_location_id and do_location_id must exist in df at this point
    (either from the CSV directly, or from the spatial join step above).
    """
    zones = pd.read_csv(zone_lookup_path)

    pu_zones = zones.rename(columns={
        "LocationID":   "pu_location_id",
        "Borough":      "pu_borough",
        "Zone":         "pu_zone",
        "service_zone": "pu_service_zone",
    })
    do_zones = zones.rename(columns={
        "LocationID":   "do_location_id",
        "Borough":      "do_borough",
        "Zone":         "do_zone",
        "service_zone": "do_service_zone",
    })

    # Cast lookup IDs to same type as df to avoid silent merge misses
    # (df has Int16 nullable; lookup CSV reads as int64 by default)
    df = df.copy()
    df["pu_location_id"] = df["pu_location_id"].astype("Int16")
    df["do_location_id"] = df["do_location_id"].astype("Int16")
    pu_zones["pu_location_id"] = pu_zones["pu_location_id"].astype("Int16")
    do_zones["do_location_id"] = do_zones["do_location_id"].astype("Int16")

    df = df.merge(
        pu_zones[["pu_location_id", "pu_borough", "pu_zone", "pu_service_zone"]],
        on="pu_location_id", how="left",
    )
    df = df.merge(
        do_zones[["do_location_id", "do_borough", "do_zone", "do_service_zone"]],
        on="do_location_id", how="left",
    )

    # Cast string columns to category AFTER the merge so all monthly files
    # share a single unified vocabulary when concatenated
    for col in _CAT_COLS:
        if col in df.columns:
            df[col] = df[col].astype("category")

    unresolved = df["pu_borough"].isna().sum()
    if unresolved:
        logger.warning(
            "%d rows have unresolved pu_location_id (not in zone lookup or outside all zones)",
            unresolved,
        )

    return df
